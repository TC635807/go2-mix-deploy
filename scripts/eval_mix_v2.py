#!/usr/bin/env python3
"""Zero-shot MuJoCo multi-terrain benchmark for MixController v2 (.npz)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import mujoco
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from ros2_controller.mix_v2 import MixObsBuilderV2, MixPolicyV2, yaw_from_quat
from signal_io.config import load_config, robot_spec_of
from sim_env.robot import MOTOR_JOINTS, Go2Sim, make_stand_cmd
from sim_env.terrain import resolve_terrain, spawn_on_terrain


class RayScanner:
    def __init__(self, model, data, base_body: int, xy_grid: np.ndarray, max_dist: float = 5.0):
        self.model = model
        self.data = data
        self.base_body = base_body
        self.xy = np.asarray(xy_grid, dtype=np.float64)
        self.n = self.xy.shape[0]
        self.max_dist = float(max_dist)
        self._vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._pnt = np.zeros(3, dtype=np.float64)
        self._gid = np.zeros(1, dtype=np.int32)
        # Exclude robot bodies from ray hits (self-occlusion mask matches training)
        self._robot_bodies = {base_body}
        for b in range(model.nbody):
            p = int(model.body_parentid[b])
            while p > 0:
                if p == base_body:
                    self._robot_bodies.add(b)
                    break
                p = int(model.body_parentid[p])
        self._body_of_geom = np.asarray(model.geom_bodyid, dtype=int)

    def cast(self) -> tuple[np.ndarray, np.ndarray]:
        b = self.data.xpos[self.base_body]
        yaw = yaw_from_quat(self.data.xquat[self.base_body])
        c, s = np.cos(yaw), np.sin(yaw)
        dx = c * self.xy[:, 0] - s * self.xy[:, 1]
        dy = s * self.xy[:, 0] + c * self.xy[:, 1]
        dist = np.zeros(self.n, dtype=np.float64)
        mask = np.zeros(self.n, dtype=np.float64)
        # Cast from 2.0 m above base (matches Isaac Lab offset_z=20.0, global_world_only=True)
        # so stairs higher than base_z are accurately detected without penetrating risers.
        z_above = 2.0
        for i in range(self.n):
            self._pnt[0] = b[0] + dx[i]
            self._pnt[1] = b[1] + dy[i]
            self._pnt[2] = b[2] + z_above
            total_d = 0.0
            for _ in range(8):
                d = mujoco.mj_ray(self.model, self.data, self._pnt, self._vec, None, 1, -1, self._gid)
                if d < 0.0 or total_d + d > self.max_dist:
                    break
                g = int(self._gid[0])
                total_d += d
                if g >= 0 and int(self._body_of_geom[g]) not in self._robot_bodies:
                    dist[i] = total_d - z_above
                    mask[i] = 1.0
                    break
                # Ray hit a robot geom; advance slightly past it and continue down to terrain
                step = 0.02
                self._pnt[2] -= d + step
                total_d += step
        return dist, mask


def run_episode(
    pol: MixPolicyV2,
    cfg: dict,
    terrain_name: str,
    cmd: tuple[float, float, float],
    duration: float,
    delay: int,
    seed: int,
    *,
    friction: float | None = None,
    extra_mass_kg: float = 0.0,
    kp_scale: float = 1.0,
    push_force_n: float = 0.0,
    push_interval_s: float = 2.5,
    push_dur_s: float = 0.2,
    scan_noise_m: float = 0.0,
    scan_dropout: float = 0.0,
    blind: bool = False,
    video_frames: list | None = None,
    video_label: str | None = None,
    video_fps: int = 25,
    video_res: tuple[int, int] = (960, 540),
) -> dict:
    meta = resolve_terrain(terrain_name)
    rb = cfg["robots"][cfg.get("robot", "go2")]
    spec = robot_spec_of(cfg)
    home_q = np.asarray(rb["home_q"], dtype=np.float64)
    sim = Go2Sim(
        meta["scene"],
        spec=spec,
        sim_dt=float(cfg.get("sim_dt", 0.002)),
        solver_iterations=int(rb.get("solver_iterations", 100)),
        solver_ls_iterations=int(rb.get("solver_ls_iterations", 50)),
    )
    if friction is not None:
        # Override sliding friction on foot geoms and ground geoms
        for g in range(sim.model.ngeom):
            sim.model.geom_friction[g, 0] = float(friction)
    if extra_mass_kg != 0.0:
        sim.model.body_mass[sim.base_body] += float(extra_mass_kg)
    rng = np.random.default_rng(seed)
    spawn_on_terrain(sim, meta, rng=rng)

    # Joint soft limits (0.9 * range)
    jlo, jhi = [], []
    for j in MOTOR_JOINTS:
        jid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_JOINT, j)
        jlo.append(float(sim.model.jnt_range[jid, 0]))
        jhi.append(float(sim.model.jnt_range[jid, 1]))
    jlo = np.array(jlo)
    jhi = np.array(jhi)
    margin = 0.5 * (1.0 - pol.soft_limit_factor) * (jhi - jlo)
    soft_lo, soft_hi = jlo + margin, jhi - margin

    kp = float(pol.layout["action"]["pd_gain"]["kp"]) * float(kp_scale)
    kd = float(pol.layout["action"]["pd_gain"]["kd"])

    # Settle 0.4 s in home pose
    settle_cmd = make_stand_cmd(home_q, kp, kd)
    for _ in range(int(0.4 / sim.dt)):
        sim.write_cmd(settle_cmd)
        sim.step()

    builder = MixObsBuilderV2(pol, home_q, command=cmd)
    scanner = RayScanner(sim.model, sim.data, sim.base_body, builder.scan_grid(), max_dist=float(pol.layout["scan"]["max_distance"]))

    delay_buf = [np.zeros(12, dtype=np.float64) for _ in range(delay + 1)]
    substeps = int(round(0.02 / sim.dt))
    n_steps = int(round(duration / 0.02))

    p0 = sim.data.xpos[sim.base_body][:2].copy()
    zs, tilts, vxs, vys, wzs, v_errs, da_sq = [], [], [], [], [], [], []
    prev_a = np.zeros(12, dtype=np.float64)
    fell = False
    survived_steps = 0

    renderer = None
    cam = None
    if video_frames is not None:
        w_px, h_px = int(video_res[0]), int(video_res[1])
        renderer = mujoco.Renderer(sim.model, height=h_px, width=w_px)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = sim.base_body
        cam.distance = 2.0
        cam.azimuth = 135.0
        cam.elevation = -22.0
    frame_stride = max(1, int(round(50.0 / max(1, video_fps))))

    for k in range(n_steps):
        t_cur = k * 0.02
        state = sim.read_state()
        dist, mask = scanner.cast()
        if blind:
            dist[:] = 0.0
            mask[:] = 0.0
        else:
            if scan_noise_m > 0.0:
                dist = dist + rng.uniform(-scan_noise_m, scan_noise_m, size=dist.shape)
            if scan_dropout > 0.0:
                keep = (rng.random(mask.shape) >= scan_dropout).astype(np.float64)
                mask = mask * keep
        obs = builder.build(
            ang_vel_b=np.asarray(state.imu_state.gyroscope, dtype=np.float64),
            quat_wxyz=np.asarray(state.imu_state.quaternion, dtype=np.float64),
            q_deploy=state.q12(),
            dq_deploy=state.dq12(),
            scan_dist_m=dist,
            scan_mask=mask,
        )
        act_isaac = pol.act(obs)
        builder.commit_action(act_isaac)
        delay_buf.append(act_isaac.copy())
        exec_isaac = delay_buf.pop(0)
        exec_deploy = exec_isaac[pol.isaac_to_deploy]
        q_des = np.clip(home_q + pol.action_scale * exec_deploy, soft_lo, soft_hi)
        low_cmd = make_stand_cmd(q_des, kp, kd)

        # Optional periodic external push applied to trunk body
        sim.data.xfrc_applied[sim.base_body, :] = 0.0
        pushing = False
        if push_force_n > 0.0 and t_cur >= 1.5:
            phase_t = (t_cur - 1.5) % push_interval_s
            push_idx = int((t_cur - 1.5) // push_interval_s)
            if phase_t < push_dur_s:
                pushing = True
                # Alternate lateral (+y, -y) and longitudinal (+x, -x) pushes
                ang = (push_idx % 4) * (np.pi / 2.0) + np.pi / 2.0
                sim.data.xfrc_applied[sim.base_body, 0] = push_force_n * np.cos(ang)
                sim.data.xfrc_applied[sim.base_body, 1] = push_force_n * np.sin(ang)

        for _ in range(substeps):
            sim.write_cmd(low_cmd)
            sim.step()
        sim.data.xfrc_applied[sim.base_body, :] = 0.0

        if k > 0:
            da_sq.append(float(np.mean((act_isaac - prev_a) ** 2)))
        prev_a = act_isaac.copy()

        bpos = sim.data.xpos[sim.base_body]
        bquat = sim.data.xquat[sim.base_body]
        up_z = float(1.0 - 2.0 * (bquat[1] ** 2 + bquat[2] ** 2))
        tilt_deg = float(np.degrees(np.arccos(np.clip(up_z, -1.0, 1.0))))
        yaw = yaw_from_quat(bquat)
        c, s = np.cos(yaw), np.sin(yaw)
        vw = sim.data.qvel[:2]
        vx_b = float(c * vw[0] + s * vw[1])
        vy_b = float(-s * vw[0] + c * vw[1])
        wz_b = float(sim.data.qvel[5])

        zs.append(float(bpos[2]))
        tilts.append(tilt_deg)
        vxs.append(vx_b)
        vys.append(vy_b)
        wzs.append(wz_b)
        v_errs.append(float(np.hypot(vx_b - cmd[0], vy_b - cmd[1])))
        survived_steps = k + 1

        if renderer is not None and (k % frame_stride == 0):
            from PIL import Image, ImageDraw
            cam.azimuth = float(np.degrees(yaw) + 135.0)
            renderer.update_scene(sim.data, camera=cam)
            rgb = renderer.render()
            im = Image.fromarray(rgb)
            draw = ImageDraw.Draw(im)
            draw.rectangle([(12, 12), (560, 86)], fill=(15, 20, 28))
            title = video_label or f"Terrain: {terrain_name}"
            draw.text((22, 20), f"Unitree Go2 MixController v2.2  |  {title}", fill=(255, 255, 255))
            hud = f"t={t_cur:4.1f}s  vx={vx_b:+.2f}/{cmd[0]:.2f} m/s  z={bpos[2]:.2f}m  tilt={tilt_deg:4.1f} deg"
            if pushing:
                hud += f"  [PUSH {push_force_n:.0f}N!]"
            draw.text((22, 48), hud, fill=(255, 210, 80) if pushing else (160, 235, 190))
            video_frames.append(np.asarray(im))

        if tilt_deg > 70.0 or bpos[2] < 0.08:
            fell = True
            break

    if renderer is not None:
        renderer.close()

    disp = float(np.linalg.norm(sim.data.xpos[sim.base_body][:2] - p0))
    return {
        "terrain": terrain_name,
        "seed": seed,
        "survived": not fell,
        "duration_s": round(survived_steps * 0.02, 2),
        "disp_m": round(disp, 2),
        "vx_mean": round(float(np.mean(vxs)), 3),
        "vy_mean": round(float(np.mean(vys)), 3),
        "wz_mean": round(float(np.mean(wzs)), 3),
        "v_err": round(float(np.mean(v_errs)), 3),
        "z_mean": round(float(np.mean(zs)), 3),
        "tilt_max": round(float(np.max(tilts)), 1),
        "da_rms": round(float(np.sqrt(np.mean(da_sq))) if da_sq else 0.0, 3),
    }


def run_stress_suite(pol: MixPolicyV2, cfg: dict) -> None:
    def _run_case(label: str, terrain: str, cmd: tuple[float, float, float], dur: float = 8.0, delay: int = 1, seeds: int = 3, **kw):
        rows = [run_episode(pol, cfg, terrain, cmd, dur, delay, s, **kw) for s in range(seeds)]
        surv = 100.0 * sum(r["survived"] for r in rows) / len(rows)
        disp = np.mean([r["disp_m"] for r in rows])
        vx = np.mean([r["vx_mean"] for r in rows])
        vy = np.mean([r["vy_mean"] for r in rows])
        wz = np.mean([r["wz_mean"] for r in rows])
        verr = np.mean([r["v_err"] for r in rows])
        tmx = np.mean([r["tilt_max"] for r in rows])
        print(f"{label:<32} {surv:5.0f}%  disp={disp:4.2f}m  v=({vx:+.2f},{vy:+.2f},{wz:+.2f})  err={verr:.2f}  tilt={tmx:4.1f}°")

    print("\n=== 1. ZERO-VELOCITY STANDING UNDER DISTURBANCES (cmd=[0,0,0], 8s, 3 seeds) ===")
    _run_case("stand flat (clean)", "flat", (0.0, 0.0, 0.0))
    _run_case("stand flat + 40N push (0.2s)", "flat", (0.0, 0.0, 0.0), push_force_n=40.0)
    _run_case("stand flat + 60N push (0.2s)", "flat", (0.0, 0.0, 0.0), push_force_n=60.0)
    _run_case("stand flat + 80N push (0.2s)", "flat", (0.0, 0.0, 0.0), push_force_n=80.0)
    _run_case("stand flat + 100N push (0.2s)", "flat", (0.0, 0.0, 0.0), push_force_n=100.0)
    _run_case("stand rough_only + 50N push", "rough_only", (0.0, 0.0, 0.0), push_force_n=50.0)
    _run_case("stand slope_only + 50N push", "slope_only", (0.0, 0.0, 0.0), push_force_n=50.0)

    print("\n=== 2. VELOCITY TRACKING (flat, 6s, 2 seeds) ===")
    for name, c in [
        ("fwd vx=0.3", (0.3, 0.0, 0.0)),
        ("fwd vx=0.6", (0.6, 0.0, 0.0)),
        ("fwd vx=0.9", (0.9, 0.0, 0.0)),
        ("fwd vx=1.1 (OOD)", (1.1, 0.0, 0.0)),
        ("bwd vx=-0.4", (-0.4, 0.0, 0.0)),
        ("lat vy=+0.35", (0.0, 0.35, 0.0)),
        ("lat vy=-0.35", (0.0, -0.35, 0.0)),
        ("yaw wz=+0.7", (0.0, 0.0, 0.7)),
        ("turn vx=0.5 wz=-0.6", (0.5, 0.0, -0.6)),
    ]:
        _run_case(name, "flat", c, dur=6.0, seeds=2)

    print("\n=== 3. EXTERNAL PUSH REJECTION WHILE WALKING (cmd=[0.6,0,0], 8s, 3 seeds) ===")
    _run_case("walk flat + 40N push", "flat", (0.6, 0.0, 0.0), push_force_n=40.0)
    _run_case("walk flat + 60N push", "flat", (0.6, 0.0, 0.0), push_force_n=60.0)
    _run_case("walk flat + 80N push", "flat", (0.6, 0.0, 0.0), push_force_n=80.0)
    _run_case("walk flat + 100N push", "flat", (0.6, 0.0, 0.0), push_force_n=100.0)
    _run_case("walk rough + 60N push", "rough_only", (0.6, 0.0, 0.0), push_force_n=60.0)

    print("\n=== 4. UNSEEN SURFACE / DYNAMICS / SENSOR OOD GENERALIZATION (cmd=[0.6,0,0], 8s, 3 seeds) ===")
    for mu in (0.15, 0.25, 0.40, 0.80, 1.20):
        _run_case(f"flat friction mu={mu:.2f}", "flat", (0.6, 0.0, 0.0), friction=mu)
    _run_case("hyb2 slippery mu=0.25", "hyb2", (0.6, 0.0, 0.0), friction=0.25)
    _run_case("hyb2 sticky mu=1.00", "hyb2", (0.6, 0.0, 0.0), friction=1.00)
    _run_case("flat payload +2.0 kg", "flat", (0.6, 0.0, 0.0), extra_mass_kg=2.0)
    _run_case("flat payload +4.0 kg (OOD)", "flat", (0.6, 0.0, 0.0), extra_mass_kg=4.0)
    _run_case("flat kp -20% (kp=16)", "flat", (0.6, 0.0, 0.0), kp_scale=0.8)
    _run_case("flat kp +20% (kp=24)", "flat", (0.6, 0.0, 0.0), kp_scale=1.2)
    _run_case("flat delay=0 steps", "flat", (0.6, 0.0, 0.0), delay=0)
    _run_case("flat delay=2 steps", "flat", (0.6, 0.0, 0.0), delay=2)
    _run_case("flat delay=3 steps (OOD)", "flat", (0.6, 0.0, 0.0), delay=3)
    _run_case("hyb2 scan noise 5cm + 30% drop", "hyb2", (0.6, 0.0, 0.0), scan_noise_m=0.05, scan_dropout=0.30)
    _run_case("hyb2 100% blind (mask=0)", "hyb2", (0.6, 0.0, 0.0), blind=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument(
        "--terrains",
        nargs="+",
        default=["flat", "slope_only", "rough_only", "rubble", "bg200", "stg1", "wide_h050", "wide_h080", "hyb2", "mixed1"],
    )
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--cmd", type=float, nargs=3, default=[0.6, 0.0, 0.0])
    ap.add_argument("--delay", type=int, default=1)
    ap.add_argument("--stress", action="store_true", help="Run full disturbance/tracking/OOD robustness suite")
    ap.add_argument("--demo-video", default=None, help="Render a 4-clip complex-terrain showcase video (.mp4)")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    pol = MixPolicyV2.from_npz(args.policy)
    cfg = load_config(os.path.join(PROJECT_ROOT, "config", "go2_sim.json"), overrides={"robot": "go2"})
    if args.demo_video:
        import subprocess
        frames: list[np.ndarray] = []
        clips = [
            ("stg1", (0.6, 0.0, 0.0), 8.0, 0, {"video_label": "Vertical Stairs (6-11 cm)"}),
            ("wide_h110", (0.6, 0.0, 0.0), 8.0, 1, {"video_label": "Tall Stairs (11 cm riser)"}),
            ("hyb2", (0.6, 0.0, 0.0), 8.0, 0, {"video_label": "Hybrid Boxes + Stairs + Rough"}),
            ("rough_only", (0.6, 0.0, 0.0), 8.0, 0, {"push_force_n": 60.0, "video_label": "Rough Terrain + 60N Push"}),
        ]
        for tr, cmd, dur, seed, extra in clips:
            r = run_episode(pol, cfg, tr, cmd, dur, args.delay, seed, video_frames=frames, video_fps=20, video_res=(640, 360), **extra)
            print(f"[clip] {tr}: survived={r['survived']} disp={r['disp_m']}m vx={r['vx_mean']} z={r['z_mean']} tilt={r['tilt_max']}°", flush=True)
        raw_path = args.demo_video + ".npy"
        arr = np.stack(frames, axis=0)
        np.save(raw_path, arr)
        # Encode AVI (MJPG) via IsaacLab venv OpenCV (always supported without system ffmpeg)
        enc_py = "/home/tc63/Issac Lab/IsaacLab-3.0/.venv/bin/python"
        code = (
            "import sys, cv2, numpy as np; "
            "arr = np.load(sys.argv[1]); "
            "h, w = arr.shape[1], arr.shape[2]; "
            "vw = cv2.VideoWriter(sys.argv[2], cv2.VideoWriter_fourcc(*'MJPG'), 20.0, (w, h)); "
            "assert vw.isOpened(), 'VideoWriter failed to open'; "
            "[vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR)) for f in arr]; "
            "vw.release(); print('Wrote', sys.argv[2], arr.shape)"
        )
        subprocess.run([enc_py, "-c", code, raw_path, args.demo_video], check=True)
        os.remove(raw_path)
        return 0
    if args.stress:
        run_stress_suite(pol, cfg)
        return 0
    t0 = time.time()
    all_res = []
    print(f"Policy: {args.policy} (iter={pol.meta.get('iter')}, action_scale={pol.action_scale}, delay={args.delay})")
    print(f"{'Terrain':<12} {'Surv':>6} {'Disp(m)':>8} {'vx':>6} {'v_err':>6} {'z(m)':>6} {'tilt':>6} {'|da|':>6}")
    print("-" * 64)
    for tr in args.terrains:
        rows = [run_episode(pol, cfg, tr, tuple(args.cmd), args.duration, args.delay, s) for s in range(args.seeds)]
        all_res.extend(rows)
        surv = 100.0 * sum(r["survived"] for r in rows) / len(rows)
        disp = np.mean([r["disp_m"] for r in rows])
        vx = np.mean([r["vx_mean"] for r in rows])
        verr = np.mean([r["v_err"] for r in rows])
        zm = np.mean([r["z_mean"] for r in rows])
        tmx = np.mean([r["tilt_max"] for r in rows])
        da = np.mean([r["da_rms"] for r in rows])
        print(f"{tr:<12} {surv:5.0f}% {disp:8.2f} {vx:6.2f} {verr:6.2f} {zm:6.3f} {tmx:5.1f}° {da:6.3f}")
    overall = 100.0 * sum(r["survived"] for r in all_res) / len(all_res)
    print("-" * 64)
    print(f"Overall survival: {overall:.1f}% ({sum(r['survived'] for r in all_res)}/{len(all_res)}) in {time.time()-t0:.1f}s")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"policy": args.policy, "meta": pol.meta, "results": all_res}, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
