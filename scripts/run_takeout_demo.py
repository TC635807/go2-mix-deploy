#!/usr/bin/env python3
"""End-to-end Go2+Z1 Downstairs Takeout Delivery Demo with Real OpenCode Go VLM."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

DEPLOY_ROOT = Path("/home/tc63/mujoco/go2-mix-deploy")
sys.path.insert(0, str(DEPLOY_ROOT))

import numpy as np
from PIL import Image, ImageDraw

from locomanip.semantic_vlm import SemanticVLMPlanner
from locomanip.takeout_orchestrator import TakeoutOrchestrator
from locomanip.takeout_scene import build_takeout_delivery_model


def save_storyboard(frames: list[tuple[str, np.ndarray]], out_path: Path) -> None:
    if not frames:
        return
    # Arrange up to 6 panels in a 2x3 grid
    panels = frames[:6]
    h, w, _ = panels[0][1].shape
    cols = min(3, len(panels))
    rows = (len(panels) + cols - 1) // cols
    bar_h = 34
    canvas = Image.new("RGB", (cols * w, rows * (h + bar_h)), (24, 26, 32))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, img_np) in enumerate(panels):
        r, c = divmod(idx, cols)
        x0, y0 = c * w, r * (h + bar_h)
        canvas.paste(Image.fromarray(img_np), (x0, y0 + bar_h))
        draw.rectangle([x0, y0, x0 + w, y0 + bar_h], fill=(32, 36, 46))
        draw.text((x0 + 12, y0 + 10), label, fill=(240, 244, 248))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def save_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 20) -> bool:
    if not frames:
        return False
    import shutil
    import subprocess

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        h, w, _ = frames[0].shape
        cmd = [
            ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
            "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "23", str(out_path),
        ]
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            assert proc.stdin is not None
            for fr in frames:
                proc.stdin.write(fr.tobytes())
            proc.stdin.close()
            proc.wait(timeout=60)
            return proc.returncode == 0
        except Exception as e:
            print(f"[Video] ffmpeg failed: {e}")
    # Fallback: animated GIF (every 2nd frame at 10 fps)
    gif_path = out_path.with_suffix(".gif")
    imgs = [Image.fromarray(f).resize((320, 240)) for f in frames[::2]]
    imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=100, loop=0)
    print(f"[Video] Saved fallback GIF: {gif_path}")
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--instruction",
        type=str,
        default="帮我下楼取一下一楼的外卖，放到二楼门口的绿色托盘上，里面有热汤请轻拿轻放。",
    )
    parser.add_argument("--mass", type=float, default=1.5)
    parser.add_argument(
        "--policy",
        type=str,
        default=str(DEPLOY_ROOT / "ros2_controller/policies/go2_expert_z1_heavy10kg_v2.npz"),
    )
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENCODE_API_KEY", ""))
    parser.add_argument("--door-open", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--tag", type=str, default="full_closed_door")
    args = parser.parse_args()

    model, objects = build_takeout_delivery_model(takeout_mass_kg=args.mass)
    planner = SemanticVLMPlanner(api_key=args.api_key)
    orch = TakeoutOrchestrator(model, objects, Path(args.policy), planner)
    try:
        report = orch.run_mission(
            instruction=args.instruction,
            door_initially_open=args.door_open,
            record_video=not args.no_video,
        )
        out_dir = DEPLOY_ROOT / "logs"
        out_dir.mkdir(parents=True, exist_ok=True)
        rep_path = out_dir / f"takeout_report_{args.tag}.json"
        rep_path.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")

        sb_path = out_dir / f"takeout_storyboard_{args.tag}.png"
        save_storyboard(orch.storyboard_frames, sb_path)

        mp4_ok = False
        if not args.no_video and orch.video_frames:
            mp4_ok = save_mp4(orch.video_frames, out_dir / f"takeout_demo_{args.tag}.mp4", fps=20)

        print("\n=== TAKEOUT MISSION SUMMARY ===")
        print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
        print(f"Saved report: {rep_path}")
        print(f"Saved storyboard: {sb_path} ({len(orch.storyboard_frames)} panels)")
        if mp4_ok:
            print(f"Saved video: {out_dir / f'takeout_demo_{args.tag}.mp4'} ({len(orch.video_frames)} frames)")
    finally:
        orch.close()


if __name__ == "__main__":
    main()
