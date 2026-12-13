#!/usr/bin/env python3
"""End-to-end Plan-A Mobile Pick-and-Place runner (VLM + RL Leg + 6D Admittance Z1 Arm)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

DEPLOY_ROOT = Path("/home/tc63/mujoco/go2-mix-deploy")
if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))

from locomanip.orchestrator import LocoManipOrchestrator
from locomanip.scene import build_mobile_pick_place_model

DEFAULT_NPZ = DEPLOY_ROOT / "ros2_controller/policies/go2_expert_rough_v1_3k.npz"
OUT_DIR = DEPLOY_ROOT / "logs/go2_z1_audit"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="把桌上红色方块搬到右侧绿色托盘，轻拿轻放")
    parser.add_argument("--npz", type=str, default=str(DEFAULT_NPZ))
    parser.add_argument("--vlm", type=str, default="mock", choices=["mock", "api"])
    parser.add_argument("--masses", type=str, default="0.5,2.0", help="Comma-separated object masses in kg")
    parser.add_argument("--out-strip", type=str, default="locomanip_storyboard.png")
    args = parser.parse_args()

    npz_path = Path(args.npz)
    masses = [float(x) for x in args.masses.split(",") if x.strip()]
    print(f"Policy: {npz_path.name} | VLM: {args.vlm} | Task: {args.task}\n")

    for idx, mass_kg in enumerate(masses):
        model, objects = build_mobile_pick_place_model(object_mass_kg=mass_kg)
        orch = LocoManipOrchestrator(model, objects, npz_path=npz_path, vlm_mode=args.vlm)
        render = idx == 0
        m = orch.run_task(args.task, render_storyboard=render)
        total_top_kg = 4.695 + mass_kg
        print(
            f"  [obj={mass_kg:4.1f}kg | top_total={total_top_kg:5.2f}kg] "
            f"success={m.success} | fallen={m.fallen} | grasp={m.grasp_acquired} | placed={m.placed_in_tray} | "
            f"t={m.total_time_s:.1f}s | min_z={m.min_base_z_m:.3f}m | "
            f"max_tilt(walk/manip)={m.max_tilt_walk_deg:.1f}/{m.max_tilt_manip_deg:.1f}deg | "
            f"max_ee_F={m.max_ee_force_n:.1f}N"
        )
        if render and orch.captured_frames:
            from PIL import Image
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            frames = orch.captured_frames[:6]
            strip = np.concatenate(frames, axis=1)
            out_path = OUT_DIR / args.out_strip
            Image.fromarray(strip).save(out_path)
            print(f"    Saved {len(frames)}-frame storyboard -> {out_path}")


if __name__ == "__main__":
    main()
