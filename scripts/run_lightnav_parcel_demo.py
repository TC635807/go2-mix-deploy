#!/usr/bin/env python3
"""Run Go2 + Z1 + LightOriginsHQ/LightNav-0.5 + RoboCasa PBR Realistic Parcel Delivery Demo (NO WELD)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

DEPLOY_ROOT = Path("/home/tc63/mujoco/go2-mix-deploy")
sys.path.insert(0, str(DEPLOY_ROOT))

import numpy as np
from PIL import Image, ImageDraw

from locomanip.lightnav_orchestrator import LightNavParcelOrchestrator
from locomanip.realistic_parcel_scene import build_realistic_parcel_model


def save_storyboard(frames: list[tuple[str, np.ndarray]], out_path: Path) -> None:
    if not frames:
        return
    panels = frames[:6]
    h, w, _ = panels[0][1].shape
    cols = min(3, len(panels))
    rows = (len(panels) + cols - 1) // cols
    bar_h = 30
    canvas = Image.new("RGB", (cols * w, rows * (h + bar_h)), (20, 22, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, img_np) in enumerate(panels):
        r, c = divmod(idx, cols)
        x0, y0 = c * w, r * (h + bar_h)
        canvas.paste(Image.fromarray(img_np), (x0, y0 + bar_h))
        draw.rectangle([x0, y0, x0 + w, y0 + bar_h], fill=(28, 32, 42))
        draw.text((x0 + 10, y0 + 8), label, fill=(240, 245, 250))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def save_video(frames: list[np.ndarray], out_mp4: Path, fps: int = 15) -> Path:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg = None
    if ffmpeg:
        h, w, _ = frames[0].shape
        cmd = [
            ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
            "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "22", str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait(timeout=120)
        if proc.returncode == 0:
            return out_mp4
    # Fallback: 1x real-time GIF (every 2nd frame at 7.5 fps -> 133 ms/frame)
    gif_path = out_mp4.with_suffix(".gif")
    imgs = [Image.fromarray(f).resize((480, 360), Image.Resampling.BILINEAR) for f in frames[::2]]
    imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=133, loop=0)
    return gif_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruction", type=str, default="从二楼房间开门下楼到一楼取走大理石柜台上的饮料快递，再带回二楼放到木桌绿色托盘上。")
    parser.add_argument("--mass", type=float, default=0.45)
    parser.add_argument("--policy", type=str, default=str(DEPLOY_ROOT / "ros2_controller/policies/go2_expert_z1_heavy10kg_v2.npz"))
    parser.add_argument("--lightnav-url", type=str, default="http://127.0.0.1:8055")
    parser.add_argument("--tag", type=str, default="lightnav05_realistic_noweld")
    parser.add_argument("--render-video", action="store_true", help="Render 1x MP4 video after mission (auto-enabled on success unless --no-video)")
    parser.add_argument("--no-video", action="store_true", help="Skip MP4 video rendering for ultra-fast verification")
    args = parser.parse_args()

    model, objects = build_realistic_parcel_model(parcel_mass_kg=args.mass)
    orch = LightNavParcelOrchestrator(model, objects, Path(args.policy), lightnav_url=args.lightnav_url)
    try:
        if not orch.vlm.health():
            raise SystemExit(f"LightNav-0.5 server not reachable at {args.lightnav_url}")
        report = orch.run_mission(args.instruction, record_video=(not args.no_video))
        out_dir = DEPLOY_ROOT / "logs"
        out_dir.mkdir(parents=True, exist_ok=True)

        rep_path = out_dir / f"report_{args.tag}.json"
        rep_json = json.dumps(asdict(report), ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        rep_path.write_text(rep_json, encoding="utf-8")

        sb_path = out_dir / f"storyboard_{args.tag}.png"
        save_storyboard(orch.storyboard_frames, sb_path)

        vid_path = None
        if (not args.no_video) and (report.success or args.render_video):
            orch.render_recorded_video()
            if orch.video_frames:
                vid_path = save_video(orch.video_frames, out_dir / f"video_{args.tag}.mp4", fps=10)

        print("\n=== LIGHTNAV-0.5 REALISTIC PARCEL MISSION REPORT ===")
        print(rep_json)
        print(f"Report: {rep_path}")
        print(f"Storyboard: {sb_path} ({len(orch.storyboard_frames)} panels)")
        if vid_path is not None:
            print(f"Video: {vid_path} ({len(orch.video_frames)} frames @ 10fps)")
        else:
            print(f"Video: skipped (success={report.success}, snapshots={len(orch._traj_snapshots)})")
    finally:
        orch.close()


if __name__ == "__main__":
    main()
