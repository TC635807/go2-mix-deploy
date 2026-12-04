"""Pure-numpy deployment backend for MixController v2 (DreamWaQ 50Hz CENet + 2-ch Scan CNN).

Reads all contract parameters (obs scales, scan geometry, action_scale, joint_names permutation,
PD gains) directly from the self-describing ``.npz`` bundle exported by ``MixControler4go2``.
"""

from __future__ import annotations

import json
from collections import deque
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ros2_controller.controller import BaseController
from signal_io.msg import NUM_JOINT, LowCmd, LowState
from sim_env.robot import MOTOR_JOINTS, make_stand_cmd


def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))


def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    return x @ w.T + b


def _conv2d_1x1(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """2D 1x1 convolution matching PyTorch ``nn.Conv2d(..., kernel_size=1, stride=1, padding=0)``."""
    out = np.einsum("nchw,oc->nohw", x, w[:, :, 0, 0])
    return out + b.reshape(1, w.shape[0], 1, 1)


def _conv2d_3x3(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1, pad: int = 1) -> np.ndarray:
    """2D cross-correlation matching PyTorch ``nn.Conv2d(..., kernel_size=3, stride=stride, padding=pad)``."""
    n, c, h, wd = x.shape
    o = w.shape[0]
    if pad > 0:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        h += 2 * pad
        wd += 2 * pad
    oh = (h - 3) // stride + 1
    ow = (wd - 3) // stride + 1
    cols = np.empty((n, c, oh, ow, 9), dtype=x.dtype)
    k = 0
    for dy in range(3):
        for dx in range(3):
            cols[..., k] = x[:, :, dy : dy + oh * stride : stride, dx : dx + ow * stride : stride]
            k += 1
    out = np.einsum("nchwk,ock->nohw", cols, w.reshape(o, c, 9))
    return out + b.reshape(1, o, 1, 1)


def quat_rotate_inv(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector ``v`` from world frame into body frame using wxyz quaternion."""
    w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    # R^T @ v using inverse quaternion (w, -x, -y, -z)
    qv = np.array([-x, -y, -z], dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def yaw_from_quat(q_wxyz: np.ndarray) -> float:
    w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class MixPolicyV2:
    """Deterministic numpy inference for ``MixActorModel`` (CENet + ScanEncoder + Trunk)."""

    def __init__(self, weights: Dict[str, np.ndarray], layout: dict, meta: dict):
        self.w = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}
        self.layout = layout
        self.meta = meta
        self.obs_dim = int(layout["obs_dim"])
        self.action_dim = int(layout["action"]["dim"])
        self.action_scale = float(layout["action"]["action_scale"])
        self.soft_limit_factor = float(layout["action"].get("soft_joint_pos_limit_factor", 0.9))
        self.scan_nx = int(layout["scan"]["nx"])
        self.scan_ny = int(layout["scan"]["ny"])
        self.scan_n = int(layout["scan"]["n"])
        self.proprio_dim = int(layout["history"]["frame_dim"])
        self.history_len = int(layout["history"]["len"])
        self.past_frames = int(layout["history"]["past_frames"])

        # Exact joint permutations between deploy order (MOTOR_JOINTS) and training Isaac order
        isaac_names: List[str] = list(layout["joint"]["isaac_order"])
        deploy_names: List[str] = list(layout["joint"].get("deploy_order") or MOTOR_JOINTS)
        self.deploy_to_isaac = np.array([deploy_names.index(n) for n in isaac_names], dtype=int)
        self.isaac_to_deploy = np.array([isaac_names.index(n) for n in deploy_names], dtype=int)

        self._scan_x_min = float(layout["scan"]["x_range"][0])
        self._scan_x_max = float(layout["scan"]["x_range"][1])
        self._scan_y_min = float(layout["scan"]["y_range"][0])
        self._scan_y_max = float(layout["scan"]["y_range"][1])
        self._has_foot_enc = "foot_enc.mlp.0.weight" in self.w
        if self._has_foot_enc:
            self._q_home_isaac = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5], dtype=np.float64)
            self._hip_ox = np.array([0.1934, 0.1934, -0.1934, -0.1934], dtype=np.float64)
            self._hip_oy = np.array([0.0465, -0.0465, 0.0465, -0.0465], dtype=np.float64)
            self._hip_ly = np.array([0.0955, -0.0955, 0.0955, -0.0955], dtype=np.float64)
            dx = np.array([-0.05, 0.00, 0.05, 0.10, 0.15], dtype=np.float64)
            dy = np.array([-0.10, -0.05, 0.00, 0.05, 0.10], dtype=np.float64)
            gx, gy = np.meshgrid(dx, dy, indexing="ij")
            self._patch_dx = gx.reshape(1, 1, 25)
            self._patch_dy = gy.reshape(1, 1, 25)

        # Trunk layer indices (rsl_rl MLP stores Linear at even indices 0, 2, 4...)
        self._trunk_layers = sorted(
            int(k.split(".")[1]) for k in self.w if k.startswith("trunk.") and k.endswith(".weight")
        )

    @staticmethod
    def is_mix_v2_npz(path: str) -> bool:
        try:
            with np.load(path) as z:
                if "meta" not in z.files:
                    return False
                meta = json.loads(str(z["meta"]))
                return meta.get("actor_arch") == "mix_cenet_cnn_v2"
        except Exception:
            return False

    @classmethod
    def from_npz(cls, path: str) -> "MixPolicyV2":
        with np.load(path) as z:
            layout = json.loads(bytes(z["obs_layout"]).decode("utf-8"))
            meta = json.loads(str(z["meta"]))
            weights = {k: z[k] for k in z.files if k not in ("obs_layout", "obs_layout_sha256", "meta")}
        return cls(weights, layout, meta)

    def _cenet_encode(self, hist_flat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = _elu(_linear(hist_flat, self.w["cenet.encoder.0.weight"], self.w["cenet.encoder.0.bias"]))
        h = _elu(_linear(h, self.w["cenet.encoder.2.weight"], self.w["cenet.encoder.2.bias"]))
        v_hat = _linear(h, self.w["cenet.v_head.weight"], self.w["cenet.v_head.bias"])
        mu = _linear(h, self.w["cenet.mu_head.weight"], self.w["cenet.mu_head.bias"])
        return v_hat, mu

    def _scan_encode(self, scan_2ch: np.ndarray) -> np.ndarray:
        w0 = self.w["scan_enc.conv.0.weight"]
        if w0.shape[1] == 4:
            # v4 Full-Resolution CoordConv (zero stride-2 downsampling): [h, mask, x, y]
            n, _, nx, ny = scan_2ch.shape
            xs = np.broadcast_to(np.linspace(-1.0, 1.0, nx, dtype=np.float64).reshape(1, 1, nx, 1), (n, 1, nx, ny))
            ys = np.broadcast_to(np.linspace(-1.0, 1.0, ny, dtype=np.float64).reshape(1, 1, 1, ny), (n, 1, nx, ny))
            x = np.concatenate((scan_2ch, xs, ys), axis=1)
            x = _elu(_conv2d_3x3(x, w0, self.w["scan_enc.conv.0.bias"], stride=1, pad=1))
            w2 = self.w["scan_enc.conv.2.weight"]
            if w2.shape[-1] == 1:
                x = _elu(_conv2d_1x1(x, w2, self.w["scan_enc.conv.2.bias"]))
            else:
                x = _elu(_conv2d_3x3(x, w2, self.w["scan_enc.conv.2.bias"], stride=1, pad=1))
                x = _elu(_conv2d_1x1(x, self.w["scan_enc.conv.4.weight"], self.w["scan_enc.conv.4.bias"]))
        else:
            # Legacy v2/v3 2-ch stride-2 ScanEncoder
            x = _elu(_conv2d_3x3(scan_2ch, w0, self.w["scan_enc.conv.0.bias"], stride=1, pad=1))
            x = _elu(_conv2d_3x3(x, self.w["scan_enc.conv.2.weight"], self.w["scan_enc.conv.2.bias"], stride=2, pad=1))
            x = _elu(_conv2d_3x3(x, self.w["scan_enc.conv.4.weight"], self.w["scan_enc.conv.4.bias"], stride=2, pad=1))
        x = x.reshape(x.shape[0], -1)
        return _elu(_linear(x, self.w["scan_enc.fc.1.weight"], self.w["scan_enc.fc.1.bias"]))

    def _foot_encode(self, q_rel_isaac: np.ndarray, scan_h_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """NumPy equivalent of v5 FootPatchEncoder (analytic FK + bilinear 5x5 patch + shared MLP)."""
        n = q_rel_isaac.shape[0]
        q = (q_rel_isaac + self._q_home_isaac).reshape(n, 4, 3)
        qh, qt, qc = q[..., 0], q[..., 1], q[..., 2]
        l1, l2 = 0.213, 0.213
        xl = -l1 * np.sin(qt) - l2 * np.sin(qt + qc)
        zl = -l1 * np.cos(qt) - l2 * np.cos(qt + qc)
        xb = self._hip_ox + xl
        yb = self._hip_oy + self._hip_ly * np.cos(qh) - zl * np.sin(qh)
        zb = self._hip_ly * np.sin(qh) + zl * np.cos(qh)
        foot_pos = np.stack((xb, yb, zb), axis=-1)  # (N, 4, 3)

        qx = foot_pos[..., 0:1] + self._patch_dx  # (N, 4, 25)
        qy = foot_pos[..., 1:2] + self._patch_dy
        ix = np.clip((qx - self._scan_x_min) / (self._scan_x_max - self._scan_x_min) * (self.scan_nx - 1), 0.0, self.scan_nx - 1.0)
        iy = np.clip((qy - self._scan_y_min) / (self._scan_y_max - self._scan_y_min) * (self.scan_ny - 1), 0.0, self.scan_ny - 1.0)
        x0 = np.floor(ix).astype(int)
        y0 = np.floor(iy).astype(int)
        x1 = np.minimum(x0 + 1, self.scan_nx - 1)
        y1 = np.minimum(y0 + 1, self.scan_ny - 1)
        wx = ix - x0
        wy = iy - y0
        b_idx = np.arange(n)[:, None, None]
        v00 = scan_h_grid[b_idx, x0, y0]
        v01 = scan_h_grid[b_idx, x0, y1]
        v10 = scan_h_grid[b_idx, x1, y0]
        v11 = scan_h_grid[b_idx, x1, y1]
        patches = (1 - wx) * (1 - wy) * v00 + (1 - wx) * wy * v01 + wx * (1 - wy) * v10 + wx * wy * v11  # (N, 4, 25)

        leg_in = np.concatenate((patches, foot_pos), axis=-1).reshape(n * 4, 28)
        h = _elu(_linear(leg_in, self.w["foot_enc.mlp.0.weight"], self.w["foot_enc.mlp.0.bias"]))
        h = _elu(_linear(h, self.w["foot_enc.mlp.2.weight"], self.w["foot_enc.mlp.2.bias"]))
        return h.reshape(n, -1), foot_pos.reshape(n, 12)

    def forward_batch(self, flat_obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run deterministic forward pass on ``(B, obs_dim)`` -> ``(actions (B,12), v_hat (B,3), mu (B,16))``."""
        x = np.asarray(flat_obs, dtype=np.float64)
        n = x.shape[0]
        p = self.proprio_dim
        sn = self.scan_n
        curr = x[:, 0:p]
        scan_h = x[:, p : p + sn]
        scan_m = x[:, p + sn : p + 2 * sn]
        past = x[:, p + 2 * sn : p + 2 * sn + self.past_frames * p]
        hist_flat = np.concatenate((past, curr), axis=-1)
        scan = np.stack((scan_h, scan_m), axis=1).reshape(n, 2, self.scan_nx, self.scan_ny)

        v_hat, mu = self._cenet_encode(hist_flat)
        scan_feat = self._scan_encode(scan)
        if self._has_foot_enc:
            foot_feat, foot_pos = self._foot_encode(curr[:, 9:21], scan[:, 0, :, :])
            h = np.concatenate((curr, v_hat, mu, scan_feat, foot_feat, foot_pos), axis=-1)
        else:
            h = np.concatenate((curr, v_hat, mu, scan_feat), axis=-1)
        for idx in self._trunk_layers[:-1]:
            h = _elu(_linear(h, self.w[f"trunk.{idx}.weight"], self.w[f"trunk.{idx}.bias"]))
        last = self._trunk_layers[-1]
        act = _linear(h, self.w[f"trunk.{last}.weight"], self.w[f"trunk.{last}.bias"])
        return act, v_hat, mu

    def act(self, flat_obs: np.ndarray) -> np.ndarray:
        act, _, _ = self.forward_batch(flat_obs.reshape(1, -1))
        return act[0]


class MixObsBuilderV2:
    """50 Hz observation builder for MixController v2 (599 dims, Isaac joint order)."""

    def __init__(self, policy: MixPolicyV2, home_q_deploy: np.ndarray, command: Sequence[float] = (0.5, 0.0, 0.0)):
        self.policy = policy
        self.layout = policy.layout
        self.home_q_deploy = np.asarray(home_q_deploy, dtype=np.float64).reshape(12)
        self.home_q_isaac = self.home_q_deploy[policy.deploy_to_isaac]
        self.command = np.asarray(command, dtype=np.float64).reshape(3)
        self.scan_nx = policy.scan_nx
        self.scan_ny = policy.scan_ny
        self.scan_n = policy.scan_n
        sc = self.layout["scan"]
        self.scan_h0 = float(sc["h0"])
        self.scan_clip = float(sc["raw_clip_m"])
        self.scan_scale = float(sc["scale"])
        self.scan_x = tuple(float(v) for v in sc["x_range"])
        self.scan_y = tuple(float(v) for v in sc["y_range"])
        self.reset()

    def reset(self) -> None:
        self._last_action_isaac = np.zeros(12, dtype=np.float64)
        self._past = deque(maxlen=self.policy.past_frames)

    def scan_grid(self) -> np.ndarray:
        """Return ``(187, 2)`` base-frame ``(x, y)`` coordinates in ``ordering='yx'``."""
        xs = np.linspace(self.scan_x[0], self.scan_x[1], self.scan_nx)
        ys = np.linspace(self.scan_y[0], self.scan_y[1], self.scan_ny)
        pts = np.empty((self.scan_n, 2), dtype=np.float64)
        k = 0
        for x in xs:
            for y in ys:
                pts[k, 0] = x
                pts[k, 1] = y
                k += 1
        return pts

    def build(
        self,
        ang_vel_b: np.ndarray,
        quat_wxyz: np.ndarray,
        q_deploy: np.ndarray,
        dq_deploy: np.ndarray,
        scan_dist_m: Optional[np.ndarray],
        scan_mask: Optional[np.ndarray],
        command: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        cmd = self.command if command is None else np.asarray(command, dtype=np.float64).reshape(3)
        grav = np.clip(quat_rotate_inv(quat_wxyz, np.array([0.0, 0.0, -1.0])), -1.0, 1.0)
        q_isaac = np.asarray(q_deploy, dtype=np.float64)[self.policy.deploy_to_isaac]
        dq_isaac = np.asarray(dq_deploy, dtype=np.float64)[self.policy.deploy_to_isaac]
        q_rel = q_isaac - self.home_q_isaac

        curr = np.concatenate(
            (
                np.asarray(ang_vel_b, dtype=np.float64).reshape(3) * 0.25,
                grav,
                cmd,
                q_rel,
                dq_isaac * 0.05,
                self._last_action_isaac,
            )
        )

        if scan_dist_m is None:
            scan_h = np.zeros(self.scan_n, dtype=np.float64)
            scan_m = np.ones(self.scan_n, dtype=np.float64)
        else:
            dist = np.asarray(scan_dist_m, dtype=np.float64).reshape(self.scan_n)
            m = np.ones(self.scan_n, dtype=np.float64) if scan_mask is None else np.asarray(scan_mask, dtype=np.float64).reshape(self.scan_n)
            m = np.clip(m, 0.0, 1.0)
            diff = np.clip(dist - self.scan_h0, -self.scan_clip, self.scan_clip) * m
            scan_h = diff * self.scan_scale
            scan_m = m

        if len(self._past) < self.policy.past_frames:
            while len(self._past) < self.policy.past_frames:
                self._past.append(curr.copy())
        past_flat = np.concatenate(list(self._past), axis=0)
        obs = np.concatenate((curr, scan_h, scan_m, past_flat), axis=0).astype(np.float32)

        # Push current frame into past deque for next step
        self._past.append(curr.copy())
        return obs

    def commit_action(self, action_isaac: np.ndarray) -> None:
        self._last_action_isaac = np.asarray(action_isaac, dtype=np.float64).reshape(12).copy()


class MixControllerV2(BaseController):
    """50 Hz ROS2/UDP/Sim controller wrapping ``MixPolicyV2`` + ``MixObsBuilderV2``."""

    name = "mix_v2"

    def __init__(
        self,
        policy: MixPolicyV2,
        builder: MixObsBuilderV2,
        joint_lo: np.ndarray,
        joint_hi: np.ndarray,
        kp: float = 20.0,
        kd: float = 1.0,
        action_delay_steps: int = 1,
        prepose_s: float = 1.0,
        scan_fn: Optional[Callable[[LowState, float], Tuple[Optional[np.ndarray], Optional[np.ndarray]]]] = None,
    ):
        self.policy = policy
        self.builder = builder
        self.kp = float(kp)
        self.kd = float(kd)
        self.prepose_s = float(prepose_s)
        self.scan_fn = scan_fn
        self.delay_steps = max(0, int(action_delay_steps))
        self.home_q_deploy = builder.home_q_deploy.copy()
        jlo = np.asarray(joint_lo, dtype=np.float64).reshape(12)
        jhi = np.asarray(joint_hi, dtype=np.float64).reshape(12)
        margin = 0.5 * (1.0 - policy.soft_limit_factor) * (jhi - jlo)
        self.soft_lo = jlo + margin
        self.soft_hi = jhi - margin
        self._delay_buf: deque[np.ndarray] = deque(maxlen=self.delay_steps + 1)
        self.n_calls = 0
        self.reset()

    @property
    def command(self) -> np.ndarray:
        return self.builder.command

    @command.setter
    def command(self, val) -> None:
        self.builder.command = np.asarray(val, dtype=np.float64).reshape(3)

    def reset(self) -> None:
        self.builder.reset()
        self._delay_buf.clear()
        for _ in range(self.delay_steps + 1):
            self._delay_buf.append(np.zeros(12, dtype=np.float64))
        self.n_calls = 0

    def update(self, state: Optional[LowState], t: float) -> LowCmd:
        if state is None or t < self.prepose_s:
            return make_stand_cmd(self.home_q_deploy, self.kp, self.kd)
        scan_dist, scan_mask = (None, None)
        if self.scan_fn is not None:
            res = self.scan_fn(state, t)
            if res is not None:
                scan_dist, scan_mask = res
        obs = self.builder.build(
            ang_vel_b=np.asarray(state.imu_state.gyroscope, dtype=np.float64),
            quat_wxyz=np.asarray(state.imu_state.quaternion, dtype=np.float64),
            q_deploy=state.q12(),
            dq_deploy=state.dq12(),
            scan_dist_m=scan_dist,
            scan_mask=scan_mask,
        )
        act_isaac = self.policy.act(obs)
        self.builder.commit_action(act_isaac)
        self._delay_buf.append(act_isaac.copy())
        exec_isaac = self._delay_buf[0]
        exec_deploy = exec_isaac[self.policy.isaac_to_deploy]
        q_des = np.clip(self.home_q_deploy + self.policy.action_scale * exec_deploy, self.soft_lo, self.soft_hi)
        self.n_calls += 1
        return make_stand_cmd(q_des, self.kp, self.kd)
