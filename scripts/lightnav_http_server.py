#!/usr/bin/env python3
"""Local HTTP JSON bridge for LightOriginsHQ/LightNav-0.5 (4-bit NF4 on RTX 5060 8 GB).

Runs inside /home/tc63/mujoco/venvs/lightnav (Python 3.11 + transformers==5.9.0 + bitsandbytes).
Exposes:
  GET  /health -> {"status": "ok", "model": "..."}
  POST /reset  -> {"instruction": "...", "max_lin_vel": 0.55, "max_ang_vel": 0.70}
  POST /step   -> {"rgb_b64": "<jpeg_b64>"} -> {"waypoints": [[fwd,lat,yaw],...], "is_stop": bool,
                   "apos_xy": [x,y]|null, "opos_xy": [x,y]|null, "latency_ms": float, "text": str}
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import torch
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "/home/tc63/mujoco/external/LightNav-0.5/src")

from lightnav.agent import NavAgent
from lightnav.eval_config import load_eval_config, resolve_asset_path
from lightnav.inference.config import InferenceConfig
from lightnav.inference.engine import build_engine
from lightnav.traj_vocab import load_rvq_bundle


def build_agent(model_path: str, task: str = "vlnce") -> NavAgent:
    os.environ.setdefault("LIGHTNAV_LOAD_4BIT", "1")
    cfg = InferenceConfig(model_path=model_path, backend="hf", device="cuda")
    res = build_engine(cfg, task_type=task)
    engine = res[0] if isinstance(res, tuple) else res
    eval_cfg = load_eval_config(model_path) or {}
    task_cfg = (eval_cfg.get("tasks") or {}).get(task) or eval_cfg
    tok_rel = (task_cfg.get("action_tokenizer") or {}).get("bundle_path") or "action_tokenizer/vlnce"
    tok_path = resolve_asset_path(model_path, tok_rel)
    rvq = load_rvq_bundle(str(tok_path), engine.bundle.predict_horizon)
    agent = NavAgent(engine, rvq, task=task)
    return agent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/home/tc63/mujoco/checkpoints/LightNav-0.5")
    parser.add_argument("--port", type=int, default=8055)
    parser.add_argument("--task", type=str, default="vlnce")
    args = parser.parse_args()

    print(f"[lightnav_http_server] Loading LightNav-0.5 from {args.model_path} (4-bit={os.environ.get('LIGHTNAV_LOAD_4BIT', '1')})...", flush=True)
    t0 = time.perf_counter()
    agent = build_agent(args.model_path, task=args.task)
    from transformers import AutoProcessor
    ground_proc = AutoProcessor.from_pretrained(args.model_path)
    print(f"[lightnav_http_server] Ready in {time.perf_counter() - t0:.2f}s on port {args.port}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *a):
            pass

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": args.model_path})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            try:
                if self.path == "/reset":
                    instr = str(body.get("instruction", ""))
                    agent.reset(instruction=instr)
                    self._send_json(200, {"ok": True, "instruction": instr})
                elif self.path == "/step":
                    rgb_bytes = base64.b64decode(body["rgb_b64"])
                    rgb = np.asarray(Image.open(io.BytesIO(rgb_bytes)).convert("RGB"), dtype=np.uint8)
                    t_s = time.perf_counter()
                    agent.observe(rgb)
                    pred = agent.predict()
                    dt_ms = (time.perf_counter() - t_s) * 1000.0
                    self._send_json(
                        200,
                        {
                            "waypoints": pred.waypoints.tolist(),
                            "is_stop": bool(pred.is_stop),
                            "apos_xy": list(pred.apos_xy) if pred.apos_xy is not None else None,
                            "opos_xy": list(pred.opos_xy) if pred.opos_xy is not None else None,
                            "latency_ms": round(dt_ms, 1),
                            "text": pred.text,
                        },
                    )
                elif self.path == "/ground":
                    rgb_bytes = base64.b64decode(body["rgb_b64"])
                    pil_img = Image.open(io.BytesIO(rgb_bytes)).convert("RGB").resize((320, 224), Image.Resampling.BILINEAR)
                    target_desc = str(body.get("target", "the yellow bottle"))
                    t_s = time.perf_counter()
                    bundle = agent.engine.bundle
                    model = bundle.model
                    proc = ground_proc
                    prompt_txt = (
                        f"Locate {target_desc} in this image. "
                        "Output ONLY its center pixel in normalized 0-1000 coordinates as JSON: "
                        "{\"u\": <int 0-1000>, \"v\": <int 0-1000>}. Do not output anything else."
                    )
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": pil_img},
                                {"type": "text", "text": prompt_txt},
                            ],
                        }
                    ]
                    text_in = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = proc(text=[text_in], images=[pil_img], return_tensors="pt").to(model.device)
                    with torch.inference_mode():
                        out_ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
                    gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
                    raw_text = proc.decode(gen_ids, skip_special_tokens=True).strip()
                    uv = None
                    m_json = re.search(r'"u"\s*:\s*(\d+)\s*,\s*"v"\s*:\s*(\d+)', raw_text)
                    if m_json:
                        uv = [int(m_json.group(1)), int(m_json.group(2))]
                    else:
                        nums = [int(x) for x in re.findall(r"\b(\d{1,4})\b", raw_text)]
                        if len(nums) >= 2 and nums[0] <= 1000 and nums[1] <= 1000:
                            uv = [nums[0], nums[1]]
                    dt_ms = (time.perf_counter() - t_s) * 1000.0
                    self._send_json(200, {"uv_1000": uv, "raw_text": raw_text, "latency_ms": round(dt_ms, 1)})
                else:
                    self._send_json(404, {"error": "unknown endpoint"})
            except Exception as e:
                self._send_json(500, {"error": repr(e)})

    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
