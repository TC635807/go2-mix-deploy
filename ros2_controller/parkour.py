"""Parkour 三支路策略的纯 numpy 后端 + 460 维观测构造器。

来源：``MixControler4go2`` 的 ``runs/policy_s0_full.npz``（torch 训练，rsl_rl 3.x）。
本模块把 torch 前向逐位搬到 numpy，并按 npz 里自带的 ``obs_layout``（``contract/layout.json``
的副本）拼观测 —— 段序、scale、clip 全部从布局里读，不再用 obs_dim 反推几何。

网络（与 ``mixcontroller_parkour/nets.py`` 同名同义）
-----------------------------------------------------
::

    body(70)  --MLP 256-128--> 128 (linear)
    scan(2,17,11) --conv3x3-ELU-pool2-conv3x3-ELU--> 32x5x2 --fc--> 128 (ELU)
    z(16)     --fc 32--> 32 (ELU)
    concat 288 --MLP 256-128--> 12 (linear)  = a

    辅助头（只在 10 Hz 更新时跑，不参与动作）：
    CENet(5x56 GRU128) -> v_hat(3) / mu(16) / logvar(16) / recon(56)
    IntentPredictor(16x16 + 6 stats + z16) -> 6 类 softmax
    HeightDecoder(128) -> 24x32 高程重建（部署侧只用于自检，不喂策略）

与训练侧的两处**有意**差异
--------------------------
* ``context_z`` 用 ``mu`` 而不是 ``sample(mu, logvar)``：部署侧要确定性输出，
  训练时采样的目的是正则化，均值就是它的无偏中心。
* 观测裁剪严格按布局的逐段 clip，不再叠全局 ``clip(±100)``（布局 notes.no_global_clip）。

动作语义
--------
布局里写明 ``q_des[i] = q_home[i] + a[i]``，``a`` 是网络原始输出、不做 tanh、不在策略侧裁剪；
执行侧按 ``soft_joint_pos_limit_factor = 0.9``（Isaac ``0.9 * q_range``）裁 ``q_des``。
``last_action`` 存的是原始 ``a``。
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "ParkourLayout", "ParkourPolicy", "ParkourObsMeta", "ParkourObsBuilder",
    "load_policy_any", "POLICY_KIND_PARKOUR", "POLICY_KIND_MLP",
]

POLICY_KIND_PARKOUR = "parkour_3branch_cnn"
POLICY_KIND_MLP = "brax_mlp"

#: CENet 历史帧数（训练侧 HISTORY_LEN）
HISTORY_LEN = 5
#: 10 Hz 估计器
EST_DT = 0.1
#: 高程图（critic/意图头用）几何：40x32 @ 0.05 m，offset +0.4 m
HM_NX, HM_NY, HM_RES, HM_OFFSET_X = 40, 32, 0.05, 0.4
HM_PATCH_X0, HM_PATCH_Y0, HM_PATCH_STRIDE, HM_PATCH_N = 12, 8, 1, 16
#: 扫描射线最大距离（超出算不可观测）
SCAN_MAX_DISTANCE = 5.0


# ---------------------------------------------------------------- 基础算子


def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``x``: (N, in) ；``w``: (out, in)（torch 布局，行优先 out）。"""
    return x @ w.T + b


def _conv3x3(x: np.ndarray, w: np.ndarray, b: np.ndarray, pad: int = 0) -> np.ndarray:
    """2D 相关（torch ``Conv2d`` 语义），``x``: (N,C,H,W)，``w``: (O,C,3,3)。"""
    n, c, h, wd = x.shape
    o = w.shape[0]
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        h, wd = h + 2 * pad, wd + 2 * pad
    oh, ow = h - 2, wd - 2
    cols = np.empty((n, c, oh, ow, 9), dtype=x.dtype)
    k = 0
    for dy in range(3):
        for dx in range(3):
            cols[..., k] = x[:, :, dy:dy + oh, dx:dx + ow]
            k += 1
    wf = w.reshape(o, c * 9)
    out = np.einsum("nchwk,ock->nohw", cols, wf.reshape(o, c, 9))
    return out + b.reshape(1, o, 1, 1)


def _maxpool2(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    h2, w2 = h // 2, w // 2
    return x[:, :, : h2 * 2, : w2 * 2].reshape(n, c, h2, 2, w2, 2).max(axis=(3, 5))


def _gru_step(x: np.ndarray, h: np.ndarray, w_ih, w_hh, b_ih, b_hh) -> np.ndarray:
    """单步 GRU（PyTorch 门序 r, z, n）。``x``: (N,in)，``h``: (N,hidden)。"""
    hid = h.shape[-1]
    gi = _linear(x, w_ih, b_ih)
    gh = _linear(h, w_hh, b_hh)
    r = _sigmoid(gi[:, :hid] + gh[:, :hid])
    z = _sigmoid(gi[:, hid:2 * hid] + gh[:, hid:2 * hid])
    n = np.tanh(gi[:, 2 * hid:] + r * gh[:, 2 * hid:])
    return (1.0 - z) * n + z * h


# ---------------------------------------------------------------- 布局


@dataclass
class ParkourLayout:
    """``obs_layout`` 的结构化视图（唯一权威来源）。"""

    spec: dict
    sha256: str
    meta: dict = field(default_factory=dict)

    @property
    def obs_dim(self) -> int:
        return int(self.spec.get("obs_dim", 0))

    @property
    def segments(self) -> List[dict]:
        return list(self.spec.get("segments", []))

    @property
    def action(self) -> dict:
        return dict(self.spec.get("action", {}))

    @property
    def scan(self) -> dict:
        return dict(self.spec.get("scan", {}))

    @property
    def phase(self) -> dict:
        return dict(self.spec.get("phase", {}))

    @property
    def joint(self) -> dict:
        return dict(self.spec.get("joint", {}))

    @property
    def orders(self) -> dict:
        """训练时实际用的腿序（``runtime_orders``）；旧产物缺这段时退回 layout 声明。"""
        o = dict(self.spec.get("runtime_orders") or {})
        lay_legs = list(self.joint.get("leg_order") or ["FR", "FL", "RR", "RL"])
        o.setdefault("joint_segments", lay_legs)
        o.setdefault("foot_prior", lay_legs)
        o.setdefault("phase", lay_legs)
        o.setdefault("deployment_joint_order", ["FR", "FL", "RR", "RL"])
        return o

    def seg(self, name: str) -> dict:
        for s in self.segments:
            if s["name"] == name:
                return s
        raise KeyError("布局里没有段 %r" % (name,))

    def slice_of(self, name: str) -> slice:
        s = self.seg(name)
        return slice(int(s["start"]), int(s["start"]) + int(s["len"]))

    @classmethod
    def from_npz(cls, npz_path: str) -> "ParkourLayout":
        with np.load(npz_path) as z:
            if "obs_layout" not in z.files:
                raise ValueError("%s 里没有 obs_layout，不是 parkour 导出" % npz_path)
            spec = json.loads(bytes(z["obs_layout"]).decode("utf-8"))
            sha = str(z["obs_layout_sha256"]) if "obs_layout_sha256" in z.files else ""
            meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
        return cls(spec=spec, sha256=sha, meta=meta)


# ---------------------------------------------------------------- 网络


class _CENet:
    def __init__(self, w: Dict[str, np.ndarray]):
        self.gru = (w["cenet.gru.weight_ih_l0"], w["cenet.gru.weight_hh_l0"],
                    w["cenet.gru.bias_ih_l0"], w["cenet.gru.bias_hh_l0"])
        self.v = (w["cenet.v_head.weight"], w["cenet.v_head.bias"])
        self.mu = (w["cenet.mu_head.weight"], w["cenet.mu_head.bias"])
        self.lv = (w["cenet.logvar_head.weight"], w["cenet.logvar_head.bias"])
        self.re = (w["cenet.recon_head.weight"], w["cenet.recon_head.bias"])
        self.hidden = int(w["cenet.gru.weight_hh_l0"].shape[1])

    def forward(self, hist: np.ndarray, h0: Optional[np.ndarray] = None):
        """``hist``: (N,5,56) -> (v_hat, mu, logvar, recon, h_last)。"""
        n, t, _ = hist.shape
        h = np.zeros((n, self.hidden)) if h0 is None else h0
        for i in range(t):
            h = _gru_step(hist[:, i, :], h, *self.gru)
        out = h
        v = _linear(out, *self.v)
        mu = _linear(out, *self.mu)
        lv = np.clip(_linear(out, *self.lv), -8.0, 8.0)
        rec = _linear(out, *self.re)
        return v, mu, lv, rec, h


class _IntentPredictor:
    def __init__(self, w: Dict[str, np.ndarray]):
        self.c0 = (w["predictor.conv.0.weight"], w["predictor.conv.0.bias"])
        self.c2 = (w["predictor.conv.2.weight"], w["predictor.conv.2.bias"])
        self.f0 = (w["predictor.fc.0.weight"], w["predictor.fc.0.bias"])
        self.f2 = (w["predictor.fc.2.weight"], w["predictor.fc.2.bias"])

    def forward(self, patch: np.ndarray, stats: np.ndarray, z: np.ndarray) -> np.ndarray:
        n = patch.shape[0]
        x = patch.reshape(n, 1, HM_PATCH_N, HM_PATCH_N)
        x = _elu(_conv3x3(x, *self.c0, pad=1))
        x = _elu(_conv3x3(x, *self.c2, pad=1))
        feat = x.mean(axis=(2, 3))  # AdaptiveAvgPool2d(1)
        h = np.concatenate((feat, stats, z), axis=-1)
        h = _elu(_linear(h, *self.f0))
        logits = _linear(h, *self.f2)
        e = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)


class _HeightDecoder:
    def __init__(self, w: Dict[str, np.ndarray]):
        self.l0 = (w["height_decoder.net.0.weight"], w["height_decoder.net.0.bias"])
        self.l2 = (w["height_decoder.net.2.weight"], w["height_decoder.net.2.bias"])

    def forward(self, x: np.ndarray) -> np.ndarray:
        return _linear(_elu(_linear(x, *self.l0)), *self.l2)


class ParkourPolicy:
    """三支路 actor 的 numpy 前向。接口对齐部署仓的 ``NumpyMLPPolicy``。"""

    kind = POLICY_KIND_PARKOUR

    def __init__(self, weights: Dict[str, np.ndarray], layout: ParkourLayout,
                 name: str = "parkour"):
        self.name = name
        self.layout = layout
        self.w = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}
        sc = layout.scan
        self.scan_nx = int(sc.get("nx", 17))
        self.scan_ny = int(sc.get("ny", 11))
        self.obs_dim = int(layout.obs_dim)
        self.action_dim = int(layout.action.get("dim", 12))
        self.home_offset = bool(layout.action.get("home_offset", True))
        #: 观测里的扫描段单位是「米」（特征 = clip(m,±0.35)×5 由本类乘）
        self.scan_units = "m"

        w = self.w
        self._body = (("body_mlp.0", "body_mlp.0.weight", "body_mlp.0.bias"),
                      ("body_mlp.2", "body_mlp.2.weight", "body_mlp.2.bias"),
                      ("body_mlp.4", "body_mlp.4.weight", "body_mlp.4.bias"))
        self._trunk = (("trunk.0", "trunk.0.weight", "trunk.0.bias"),
                       ("trunk.2", "trunk.2.weight", "trunk.2.bias"),
                       ("trunk.4", "trunk.4.weight", "trunk.4.bias"))
        for _n, kw, kb in self._body + self._trunk:
            if kw not in w:
                raise ValueError("npz 缺少 %s" % kw)
        self._sc0 = (w["scan_conv.0.weight"], w["scan_conv.0.bias"])
        self._sc3 = (w["scan_conv.3.weight"], w["scan_conv.3.bias"])
        self._sfc = (w["scan_fc.1.weight"], w["scan_fc.1.bias"])
        self._ctx = (w["ctx_fc.0.weight"], w["ctx_fc.0.bias"])
        self.cenet = _CENet(w)
        self.predictor = _IntentPredictor(w)
        self.decoder = _HeightDecoder(w)
        self._n_calls = 0

    # -- 腿序 -------------------------------------------------------------------
    LEG_JOINTS: tuple = ("hip_joint", "thigh_joint", "calf_joint")

    @classmethod
    def joint_names_of(cls, legs: Sequence[str]) -> List[str]:
        return [f"{leg}_{j}" for leg in legs for j in cls.LEG_JOINTS]

    @property
    def action_perm(self) -> np.ndarray:
        """policy 槽位 -> 机器人电机下标（``out[perm] = a`` 即得机顺序）。"""
        o = self.layout.orders
        pol = self.joint_names_of(o["joint_segments"])
        rob = self.joint_names_of(o["deployment_joint_order"])
        return np.array([rob.index(n) for n in pol], dtype=int)

    def to_robot(self, a: np.ndarray) -> np.ndarray:
        """把 policy 序的 12 维动作换到机顺序。"""
        a = np.asarray(a, dtype=np.float64).reshape(12)
        out = np.empty(12, dtype=np.float64)
        out[self.action_perm] = a
        return out

    # -- 构造 -------------------------------------------------------------------
    @classmethod
    def from_npz(cls, path: str, name: Optional[str] = None) -> "ParkourPolicy":
        with np.load(path) as z:
            weights = {k: z[k] for k in z.files if z[k].dtype.kind in "fiub"}
        if name is None:
            name = os.path.splitext(os.path.basename(path))[0]
        return cls(weights, ParkourLayout.from_npz(path), name=name)

    # -- 前向 -------------------------------------------------------------------
    @staticmethod
    def is_parkour_npz(path: str) -> bool:
        try:
            with np.load(path) as z:
                if "obs_layout" not in z.files:
                    return False
                meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
                return str(meta.get("actor_arch", "")) == POLICY_KIND_PARKOUR
        except Exception:
            return False

    def _gather(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """460 -> (body 70, scan (N,2,17,11), ctx 16)。"""
        lay = self.layout
        b = np.concatenate((obs[:, 0:48],
                            obs[:, lay.slice_of("phase_cos")],
                            obs[:, lay.slice_of("phase_sin")],
                            obs[:, lay.slice_of("terrain_intent_prob")],
                            obs[:, lay.slice_of("foot_prior")]), axis=-1)
        h = obs[:, lay.slice_of("scan_height")]
        m = obs[:, lay.slice_of("scan_mask")]
        scan = np.stack((h, m), axis=1).reshape(obs.shape[0], 2, self.scan_nx, self.scan_ny)
        ctx = obs[:, lay.slice_of("context_z")]
        return b, scan, ctx

    def latent(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """返回 (latent 288, body 128, scan 128, ctx 32) —— 给可视化用。"""
        obs = np.atleast_2d(np.asarray(obs, dtype=np.float64))
        body, scan, ctx = self._gather(obs)
        xb = body
        for _n, kw, kb in self._body:
            xb = _linear(xb, self.w[kw], self.w[kb])
            xb = _elu(xb) if _n != "body_mlp.4" else xb
        xs = _elu(_conv3x3(scan, *self._sc0))
        xs = _maxpool2(xs)
        xs = _elu(_conv3x3(xs, *self._sc3))
        xs = xs.reshape(xs.shape[0], -1)
        xs = _elu(_linear(xs, *self._sfc))
        xc = _elu(_linear(ctx, *self._ctx))
        lat = np.concatenate((xb, xs, xc), axis=-1)
        return lat, xb, xs, xc

    def batch(self, obs: np.ndarray) -> np.ndarray:
        obs = np.atleast_2d(np.asarray(obs, dtype=np.float64))
        if obs.shape[1] != self.obs_dim:
            raise ValueError("obs 形状 %s，期望 (N,%d)" % (obs.shape, self.obs_dim))
        if not np.all(np.isfinite(obs)):
            raise ValueError("obs 含 NaN/Inf，拒绝推理")
        lat, _, _, _ = self.latent(obs)
        x = lat
        for i, (_n, kw, kb) in enumerate(self._trunk):
            x = _linear(x, self.w[kw], self.w[kb])
            if i < len(self._trunk) - 1:
                x = _elu(x)
        self._n_calls += int(obs.shape[0])
        return x

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64).ravel()
        if x.shape[0] != self.obs_dim:
            raise ValueError("obs 长度 %d，期望 %d" % (x.shape[0], self.obs_dim))
        return self.batch(x[None, :])[0]

    def reset(self) -> None:
        pass

    # -- 辅助头 ---------------------------------------------------------------
    def scan_feature(self, diff_m: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """扫描两通道 -> 128 维卷积特征（与 actor 的 scan 支路同一段网络）。"""
        n = diff_m.shape[0]
        scan = np.stack((diff_m * float(self.layout.seg("scan_height").get("scale", 5.0)), mask),
                        axis=1).reshape(n, 2, self.scan_nx, self.scan_ny)
        xs = _elu(_conv3x3(scan, *self._sc0))
        xs = _maxpool2(xs)
        xs = _elu(_conv3x3(xs, *self._sc3))
        xs = xs.reshape(n, -1)
        return _elu(_linear(xs, *self._sfc))

    def aux_heads(self, hist: np.ndarray, stats: np.ndarray, patch: np.ndarray,
                  scan_feat: Optional[np.ndarray] = None):
        """hist (N,5,56), stats (N,6), patch (N,256), scan_feat (N,128) -> (v,z,probs,hm,h)。"""
        v, mu, _lv, _rec, h = self.cenet.forward(hist)
        probs = self.predictor.forward(patch, stats, mu)
        hm = (np.zeros((hist.shape[0], 768)) if scan_feat is None
              else self.decoder.forward(scan_feat))
        return v, mu, probs, hm, h

    def summary(self) -> Dict[str, object]:
        n = sum(int(v.size) for k, v in self.w.items()
                if k.startswith(("body_mlp", "scan_conv", "scan_fc", "ctx_fc", "trunk")))
        return {"name": self.name, "kind": self.kind, "obs_dim": self.obs_dim,
                "action_dim": self.action_dim, "scan": [self.scan_nx, self.scan_ny],
                "home_offset": self.home_offset, "actor_params": int(n),
                "joint_order_policy": self.layout.orders["joint_segments"],
                "joint_order_robot": self.layout.orders["deployment_joint_order"],
                "action_perm": self.action_perm.tolist(),
                "layout_sha256": self.layout.sha256, "n_calls": self._n_calls}


# ---------------------------------------------------------------- 观测


@dataclass
class ParkourObsMeta:
    valid: bool
    reasons: Tuple[str, ...] = ()
    linvel_source: str = "zero"
    height_scan_source: str = "zero"
    age_s: float = 0.0


class ParkourObsBuilder:
    """460 维观测构造器；段序/scale/clip 全部来自 ``ParkourLayout``。

    与 ``WalkObsBuilder`` 的差别只在「多了什么输入」，签名保持兼容：
    ``observe(state, t, base_lin_vel_world=..., height_scan=...)`` 仍能调，
    但 parkour 需要额外三样（缺了就降级并记在 meta 里）：

    ``height_scan``  已算好的扫描高度差，**单位米**，长度 187（不含 mask）
    ``scan_mask``    可观测性 {0,1}，长度 187
    ``foot_pos_body`` 四足在「yaw 对齐机体系」下的位置 (4,3)，给 foot_prior 与 v_odo
    ``hm_grid``      40x32 高程图（米，相对基座；无效处填 0），给意图头
    """

    def __init__(self, layout: ParkourLayout, home_q: Sequence[float],
                 command: Sequence[float] = (0.5, 0.0, 0.0),
                 scan_h0: float = 0.268, policy: Optional[ParkourPolicy] = None):
        self.layout = layout
        self.policy = policy
        self.home_q = np.asarray(home_q, dtype=np.float64).reshape(-1)
        if self.home_q.size != 12:
            raise ValueError("home_q 必须是 12 维")
        self._cmd = np.asarray(command, dtype=np.float64).reshape(3)
        sc = layout.scan
        self.scan_nx = int(sc.get("nx", 17))
        self.scan_ny = int(sc.get("ny", 11))
        self.scan_n = self.scan_nx * self.scan_ny
        self.scan_h0 = float(scan_h0)
        self.scan_raw_clip = float(sc.get("height_raw_clip_m", 0.35))
        self.scan_units = "m"
        self.obs_dim = int(layout.obs_dim)
        ph = layout.phase
        self.gait_freq = float(ph.get("freq_hz", 1.8))
        lay_legs = list(layout.joint.get("leg_order") or ["FR", "FL", "RR", "RL"])
        _offs = np.asarray(ph.get("leg_offset_rad", [0.0, math.pi, math.pi, 0.0]),
                           dtype=np.float64)
        _off_by_leg = dict(zip(lay_legs, _offs.tolist()))
        # 相位段的腿序 = layout.phase.leg_order（训练按它发），与关节段不同序
        self.phase_legs = list(layout.orders["phase"])
        self.phase_offset = np.array([_off_by_leg[l] for l in self.phase_legs])
        # 关节段/动作 = articulation 序；部署机顺序 = config 的 MOTOR_JOINTS 腿序
        _ord = layout.orders
        _pol_j = ParkourPolicy.joint_names_of(_ord["joint_segments"])
        _rob_j = ParkourPolicy.joint_names_of(_ord["deployment_joint_order"])
        self.joint_perm = np.array([_rob_j.index(n) for n in _pol_j], dtype=int)
        self.prior_leg_perm = np.array(
            [_ord["deployment_joint_order"].index(l) for l in _ord["foot_prior"]], dtype=int)
        # 扫描网格（机体系，x 外层 y 内层）
        xr = sc.get("x_range", [-0.4, 1.2])
        yr = sc.get("y_range", [-0.5, 0.5])
        gx = np.linspace(float(xr[0]), float(xr[1]), self.scan_nx)
        gy = np.linspace(float(yr[0]), float(yr[1]), self.scan_ny)
        GX, GY = np.meshgrid(gx, gy, indexing="ij")
        self._scan_xy = np.stack([GX.ravel(), GY.ravel()], axis=-1)
        # 高程图网格
        hx = HM_OFFSET_X + HM_RES * (np.arange(HM_NX) - (HM_NX - 1) / 2.0)
        hy = HM_RES * (np.arange(HM_NY) - (HM_NY - 1) / 2.0)
        HX, HY = np.meshgrid(hx, hy, indexing="ij")
        self._hm_xy = np.stack([HX.ravel(), HY.ravel()], axis=-1)
        self._home_policy = self.home_q[self.joint_perm]
        self._rng = np.random.default_rng(0)
        self.reset()

    # -- 兼容 WalkObsBuilder 的接口 -------------------------------------------
    @property
    def phase(self) -> float:
        return float(self._phi)

    def set_phase(self, phi: float) -> None:
        self._phi = float(_wrap_pi(phi))

    @property
    def leg_phases(self) -> np.ndarray:
        """按相位段腿序返回每腿相位。"""
        return _wrap_pi(self.phase_offset + self._phi)

    @property
    def scan_n_points(self) -> int:
        return int(self.scan_n)

    def scan_grid(self) -> np.ndarray:
        return self._scan_xy.copy()

    def hm_grid_xy(self) -> np.ndarray:
        return self._hm_xy.copy()

    def scan_feature(self, z_base, h_ground) -> np.ndarray:
        """米制高度差（clip 到 ±0.35），与 ``height_scan_feature`` 的 ×5 不同。"""
        d = np.asarray(z_base, dtype=np.float64) - np.asarray(h_ground, dtype=np.float64) \
            - self.scan_h0
        return np.clip(d, -self.scan_raw_clip, self.scan_raw_clip)

    def reset(self) -> None:
        self.last_action = np.zeros(12, dtype=np.float64)
        self._phi = float(self._rng.uniform(0.0, 2.0 * math.pi))
        self._t_prev: Optional[float] = None
        self._hist = np.zeros((HISTORY_LEN, 56), dtype=np.float64)
        self._hist_fill = 0
        self._z = np.zeros(16, dtype=np.float64)
        self._probs = np.zeros(6, dtype=np.float64)
        self._v_hat = np.zeros(3, dtype=np.float64)
        self._v_odo = np.zeros(3, dtype=np.float64)
        self._feet_prev: Optional[np.ndarray] = None
        self._t_est = -1e18
        self.last_obs: Optional[np.ndarray] = None
        self.last_meta: Optional[ParkourObsMeta] = None
        self.debug: Dict[str, np.ndarray] = {}

    # -- 相位 -----------------------------------------------------------------
    def _advance_phase(self, t: float) -> None:
        if self._t_prev is None:
            dt = 0.0
        else:
            dt = max(float(t) - self._t_prev, 0.0)
        self._t_prev = float(t)
        if dt > 0.0:
            self._phi = float(_wrap_pi(self._phi + 2.0 * math.pi * self.gait_freq * dt))

    # -- foot prior / v_odo ---------------------------------------------------
    def _foot_prior(self, foot_pos_body: np.ndarray) -> np.ndarray:
        """四足 (r,theta) 交错 8 维；训练侧每步都算（不是 10 Hz）。"""
        p = np.asarray(foot_pos_body, dtype=np.float64).reshape(4, 3)
        r = np.linalg.norm(p[:, :2], axis=-1)
        th = np.arctan2(p[:, 1], p[:, 0])
        return np.stack((r, th), axis=-1).reshape(8)

    def _odometry(self, foot_pos_body: np.ndarray, stance: np.ndarray) -> np.ndarray:
        """腿式里程计，**只在 10 Hz 慢环里调**；两次之间沿用上一次的值。

        训练侧 ``_feet_prev`` 也只在 ``EstimatorBank.update``（0.1 s 间隔）里推进，
        每步都算会把差分除数从 0.1 s 错成 0.02 s，速度放大 5 倍。
        """
        p = np.asarray(foot_pos_body, dtype=np.float64).reshape(4, 3)
        st = np.asarray(stance, dtype=np.float64).reshape(4)
        if self._feet_prev is None:
            self._feet_prev = p.copy()
            return np.zeros(3)
        v_step = -(p[:, :2] - self._feet_prev[:, :2]) / EST_DT
        cnt = max(float(st.sum()), 1.0)
        v_xy = (v_step * st[:, None]).sum(axis=0) / cnt
        self._feet_prev = p.copy()
        return np.clip(np.array([v_xy[0], v_xy[1], 0.0]), -2.0, 2.0)

    # -- 主入口 ---------------------------------------------------------------
    def observe(self, state, t: float, *, base_lin_vel_world: Optional[np.ndarray] = None,
                height_scan: Optional[np.ndarray] = None,
                scan_mask: Optional[np.ndarray] = None,
                foot_pos_body: Optional[np.ndarray] = None,
                stance: Optional[np.ndarray] = None,
                hm_grid: Optional[np.ndarray] = None,
                hm_valid: Optional[np.ndarray] = None,
                ) -> Tuple[np.ndarray, ParkourObsMeta]:
        reasons: List[str] = []
        self._advance_phase(t)
        if state is None:
            return (np.zeros(self.obs_dim, dtype=np.float32),
                    ParkourObsMeta(valid=False, reasons=("state_none",),
                                   linvel_source="zero", height_scan_source="zero",
                                   age_s=float("inf")))

        q = np.asarray(state.q12(), dtype=np.float64)
        dq = np.asarray(state.dq12(), dtype=np.float64)
        quat = np.asarray(state.imu_state.quaternion, dtype=np.float64)
        gyro = np.asarray(state.imu_state.gyroscope, dtype=np.float64)

        # ---- 扫描（米 + mask）
        if height_scan is None:
            diff_m = np.zeros(self.scan_n)
            mask = np.zeros(self.scan_n)
            reasons.append("scan_missing")
            src = "zero"
        else:
            raw = np.asarray(height_scan, dtype=np.float64).reshape(-1)
            if raw.size != self.scan_n:
                raise ValueError("height_scan 长度 %d，期望 %d" % (raw.size, self.scan_n))
            diff_m = np.clip(raw, -self.scan_raw_clip, self.scan_raw_clip)
            if scan_mask is None:
                mask = np.ones(self.scan_n)
                reasons.append("mask_missing")
            else:
                mask = np.asarray(scan_mask, dtype=np.float64).reshape(-1)
                if mask.size != self.scan_n:
                    raise ValueError("scan_mask 长度 %d，期望 %d" % (mask.size, self.scan_n))
            src = "raycast" if scan_mask is not None else "external"
        diff_m = diff_m * mask  # 未知格填标称地面 -> 特征 0（design §3.2）

        # ---- 足端（foot_prior / v_odo）
        if foot_pos_body is None:
            foot_pos_body = np.zeros((4, 3))
            reasons.append("foot_pos_missing")
        if stance is None:
            ff = np.asarray(state.foot_force, dtype=np.float64).reshape(-1)
            stance = (ff >= 1.0).astype(np.float64)
        _fp = np.asarray(foot_pos_body, dtype=np.float64).reshape(4, 3)[self.prior_leg_perm]
        _st = np.asarray(stance, dtype=np.float64).reshape(4)[self.prior_leg_perm]
        prior = self._foot_prior(_fp)

        # ---- 10 Hz 估计器：腿式里程计 + z / intent / v_hat（两次之间沿用上次的 v_odo）
        if t - self._t_est >= EST_DT - 1e-9:
            self._v_odo = self._odometry(_fp, _st)
            self._est_update(t, self._v_odo, diff_m, mask, prior, quat, gyro,
                             q[self.joint_perm], dq[self.joint_perm], hm_grid, hm_valid)
        v_odo = self._v_odo
        if self.policy is None:
            reasons.append("no_estimator")

        # ---- 线速度：v_fused = clamp(v_odo + 0.3*clip(v_hat-v_odo,±0.5), ±2)
        v_fused = np.clip(v_odo + 0.3 * np.clip(self._v_hat - v_odo, -0.5, 0.5), -2.0, 2.0)
        if base_lin_vel_world is not None:
            lin_b = np.asarray(base_lin_vel_world, dtype=np.float64).reshape(3)
            linvel_source = "oracle"
        else:
            lin_b = v_fused
            linvel_source = "estimator"

        # ---- 逐段拼装（布局驱动）
        lay = self.layout
        vals: Dict[str, np.ndarray] = {
            "base_lin_vel": lin_b,
            "base_ang_vel": gyro,
            "projected_gravity": projected_gravity(quat),
            "velocity_command": self._cmd,
            "joint_pos_rel": q[self.joint_perm] - self._home_policy,
            "joint_vel": dq[self.joint_perm],
            "last_action": self.last_action,
            "scan_height": diff_m,
            "scan_mask": mask,
            "phase_cos": np.cos(self.leg_phases),
            "phase_sin": np.sin(self.leg_phases),
            "context_z": self._z,
            "terrain_intent_prob": self._probs,
            "foot_prior": prior,
        }
        out = np.zeros(self.obs_dim, dtype=np.float64)
        for s in lay.segments:
            name, st, ln = s["name"], int(s["start"]), int(s["len"])
            if name not in vals:
                raise KeyError("观测段 %r 没有数据源" % (name,))
            v = np.asarray(vals[name], dtype=np.float64).reshape(-1)
            if v.size != ln:
                raise ValueError("段 %s 长度 %d，布局要求 %d" % (name, v.size, ln))
            v = v * float(s.get("scale", 1.0))
            cl = s.get("clip")
            if cl is not None:
                v = np.clip(v, float(cl[0]), float(cl[1]))
            out[st:st + ln] = v
        if not np.all(np.isfinite(out)):
            reasons.append("nonfinite")
            out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

        self.last_obs = out.astype(np.float32)
        meta = ParkourObsMeta(valid=not reasons, reasons=tuple(reasons),
                              linvel_source=linvel_source, height_scan_source=src,
                              age_s=0.0)
        self.last_meta = meta
        self.debug = {"v_odo": v_odo, "v_hat": self._v_hat, "z": self._z,
                      "probs": self._probs, "diff_m": diff_m, "mask": mask,
                      "prior": prior}
        return self.last_obs, meta

    # -- 10 Hz -----------------------------------------------------------------
    def _est_update(self, t, v_odo, diff_m, mask, prior, quat, gyro, q, dq,
                    hm_grid, hm_valid) -> None:
        self._t_est = float(t)
        frame = np.concatenate((
            v_odo,
            gyro,
            projected_gravity(quat),
            self._cmd,
            q - self._home_policy,
            dq,
            self.last_action,
            np.cos(self.leg_phases), np.sin(self.leg_phases),
        ))
        if frame.size != 56:
            raise RuntimeError("历史帧 %d 维，期望 56" % frame.size)
        self._hist = np.concatenate((self._hist[1:], frame[None, :]), axis=0)
        if self.policy is None:
            return
        # patch / stats
        if hm_grid is None:
            patch = np.zeros(HM_PATCH_N * HM_PATCH_N)
        else:
            g = np.asarray(hm_grid, dtype=np.float64).reshape(HM_NX, HM_NY)
            if hm_valid is not None:
                g = g * np.asarray(hm_valid, dtype=np.float64).reshape(HM_NX, HM_NY)
            patch = g[HM_PATCH_X0:HM_PATCH_X0 + HM_PATCH_N * HM_PATCH_STRIDE:HM_PATCH_STRIDE,
                      HM_PATCH_Y0:HM_PATCH_Y0 + HM_PATCH_N * HM_PATCH_STRIDE:HM_PATCH_STRIDE
                      ].reshape(-1)
        h = diff_m * mask
        stats = np.array([
            h.mean(), h.var(),
            np.abs(h[11:] - h[:-11]).mean(),
            np.abs(h.reshape(self.scan_nx, self.scan_ny)[:, 1:]
                   - h.reshape(self.scan_nx, self.scan_ny)[:, :-1]).mean(),
            h.min(), h.max(),
        ])
        sf = self.policy.scan_feature(diff_m[None, :], mask[None, :])
        v_hat, z, probs, _hm, _hstate = self.policy.aux_heads(
            self._hist[None, :, :], stats[None, :], patch[None, :], sf)
        self._v_hat = np.clip(v_hat[0], -2.0, 2.0)
        self._z = z[0]
        self._probs = probs[0]

    def commit(self, action: np.ndarray) -> None:
        """记策略**原始**输出（布局 action.last_action.raw）。"""
        self.last_action = np.asarray(action, dtype=np.float64).reshape(12).copy()

    def stats(self) -> dict:
        return {"obs_dim": self.obs_dim, "scan": [self.scan_nx, self.scan_ny],
                "joint_perm": self.joint_perm.tolist(),
                "phase_legs": self.phase_legs,
                "phase": round(self._phi, 4), "z_norm": float(np.linalg.norm(self._z)),
                "intent_argmax": int(np.argmax(self._probs)) if self._probs.any() else -1,
                "v_hat": [round(float(x), 3) for x in self._v_hat],
                "v_odo": [round(float(x), 3) for x in self._v_odo]}


# ---------------------------------------------------------------- 工具


def projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([0.0, 0.0, -1.0])
    w, x, y, z = q / n
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return np.array([-r20, -r21, -r22])


def yaw_from_quat(quat_wxyz: np.ndarray) -> float:
    w, x, y, z = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _wrap_pi(x):
    """wrap 到 [-pi, pi)；标量进标量出，数组进数组出。"""
    w = np.mod(np.asarray(x, dtype=np.float64) + np.pi, 2.0 * np.pi) - np.pi
    return float(w) if w.ndim == 0 else w


def load_policy_any(npz_path: str):
    """按 npz 内容分派：parkour 三支路 / brax MLP。"""
    if ParkourPolicy.is_parkour_npz(npz_path):
        return ParkourPolicy.from_npz(npz_path)
    from .policy import NumpyMLPPolicy

    return NumpyMLPPolicy.from_npz(npz_path)


# ---------------------------------------------------------------- 控制器


class ParkourController:
    """460 维观测 + 相对 home 动作的控制器（与 ``PolicyController`` 同接口的鸭子类型）。

    与 ``PolicyController`` 的差别只有三处，全是「parkour 需要更多输入」：
      * 扫描要 **米 + mask**（不是 ×5 之后的特征），未知格高度填 0；
      * 需要四足在 yaw 对齐机体系下的位置（foot_prior + 腿式里程计）；
      * 动作是 ``q_des = q_home + a``，``a`` 先换回机顺序再加。
    """

    def __init__(self, policy: ParkourPolicy, builder: ParkourObsBuilder,
                 kin=None, scan_fn=None, kp: float = 20.0, kd: float = 1.0,
                 joint_lo=None, joint_hi=None, prepose_s: float = 0.0,
                 prepose_kp: float = 20.0, prepose_kd: float = 1.0,
                 ramp_s: float = 0.0, start_delay_s: float = 0.0,
                 action_clip: bool = True, action_delay_steps: int = 0):
        self.policy = policy
        self.obs = builder
        self.kin = kin
        self.scan_fn = scan_fn
        self.kp, self.kd = float(kp), float(kd)
        self.home_q = np.asarray(builder.home_q, dtype=np.float64).copy()
        self.prepose_s, self.prepose_kp, self.prepose_kd = (
            float(prepose_s), float(prepose_kp), float(prepose_kd))
        self.ramp_s, self.start_delay_s = float(ramp_s), float(start_delay_s)
        self.action_clip = bool(action_clip)
        # 训练侧动作项有 0-3 控制拍的指令延迟（ParkourJointPositionActionCfg）。
        # 部署没有延迟会改变闭环相位：实测 delay=0 -> z 0.176 / vx 0.095，
        # delay=2 -> z 0.209 / vx 0.309，训练环境实测 z 0.208。故默认跟 config 走。
        self.action_delay_steps = max(0, int(action_delay_steps))
        self._delay_buf: List[np.ndarray] = []
        self.action_perm = policy.action_perm
        self._scan_n = builder.scan_n
        self._scan = np.zeros(self._scan_n)
        self.joint_lo = None if joint_lo is None else np.asarray(joint_lo, dtype=np.float64)
        self.joint_hi = None if joint_hi is None else np.asarray(joint_hi, dtype=np.float64)
        if self.joint_lo is not None and self.joint_hi is not None:
            r = self.joint_hi - self.joint_lo
            self.soft_lo, self.soft_hi = self.joint_lo + 0.05 * r, self.joint_hi - 0.05 * r
        else:
            self.soft_lo = self.soft_hi = None
        self.n_calls = self.n_prepose = self.n_clamped = 0
        self._alpha = 0.0
        self._t_last = None
        self.last_action: Optional[np.ndarray] = None
        self.last_obs: Optional[np.ndarray] = None
        self.last_meta = None
        self._scan_source = "zero"

    def reset(self) -> None:
        self.obs.reset()
        self._delay_buf = []
        self.n_calls = self.n_prepose = self.n_clamped = 0
        self._t_last = None
        self.last_action = None
        self.last_obs = None

    @property
    def last_height_scan(self):
        return None if self._scan is None else self._scan

    def _foot_pos_body(self, state) -> Optional[np.ndarray]:
        if self.kin is None:
            return None
        p = np.asarray(self.kin.foot_positions_body(state.q12()), dtype=np.float64)
        q = np.asarray(state.imu_state.quaternion, dtype=np.float64)
        w, x, y, z = q / max(float(np.linalg.norm(q)), 1e-12)
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        c, s = math.cos(yaw), math.sin(yaw)
        Rz = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])  # R_z(-yaw) 作用
        return (Rz @ R @ p.T).T

    def update(self, state, t: float):
        from signal_io.msg import NUM_JOINT, LowCmd

        cmd = LowCmd()
        if state is None:
            return cmd
        if self.prepose_s > 0.0 and t < self.prepose_s:
            self.n_prepose += 1
            self._alpha = 1.0
            for i in range(NUM_JOINT):
                m = cmd.motor_cmd[i]
                m.mode, m.q, m.dq, m.tau = 0x01, float(self.home_q[i]), 0.0, 0.0
                m.kp, m.kd = self.prepose_kp, self.prepose_kd
            return cmd
        a_alpha = 1.0
        if self.ramp_s > 0.0:
            a_alpha = 0.0 if t < self.start_delay_s else min(
                1.0, (t - self.start_delay_s) / self.ramp_s)
        self._alpha = a_alpha

        diff_m = mask = None
        if self.scan_fn is not None:
            try:
                diff_m, mask = self.scan_fn(state, t)
            except TypeError:
                diff_m = self.scan_fn(state, t)
                mask = None
        if diff_m is None:
            diff_m = np.zeros(self._scan_n)
            mask = np.zeros(self._scan_n)
            self._scan_source = "zero"
        else:
            self._scan_source = "raycast" if mask is not None else "leg_fk"
            self._scan = np.asarray(diff_m, dtype=np.float64).reshape(-1)
        ff = np.asarray(state.foot_force, dtype=np.float64).reshape(4)
        obs, meta = self.obs.observe(
            state, t, base_lin_vel_world=None,
            height_scan=diff_m, scan_mask=mask,
            foot_pos_body=self._foot_pos_body(state),
            stance=(ff >= 1.0).astype(np.float64))
        a = np.asarray(self.policy(obs), dtype=np.float64).reshape(NUM_JOINT)
        self.obs.commit(a)
        a_robot = a
        if self.action_perm is not None:
            a_robot = np.empty(NUM_JOINT, dtype=np.float64)
            a_robot[self.action_perm] = a
        q_des = self.home_q + a_robot
        if self.action_clip and self.soft_lo is not None:
            q_c = np.clip(q_des, self.soft_lo, self.soft_hi)
            if np.any(np.abs(q_c - q_des) > 1e-9):
                self.n_clamped += 1
            q_des = q_c
        if self.action_delay_steps > 0:
            self._delay_buf.append(q_des)
            if len(self._delay_buf) > self.action_delay_steps:
                q_des = self._delay_buf.pop(0)
        for i in range(NUM_JOINT):
            m = cmd.motor_cmd[i]
            m.mode, m.q, m.dq, m.tau = 0x01, float(q_des[i]), 0.0, 0.0
            m.kp, m.kd = self.kp * a_alpha, self.kd * a_alpha
        self.n_calls += 1
        self.last_action = a
        self.last_obs = obs
        self.last_meta = meta
        self._t_last = t
        return cmd

    def stats(self) -> dict:
        out = {"controller": "parkour", "policy": self.policy.name,
               "action_semantics": "q_home+a", "n_calls": self.n_calls,
               "action_delay_steps": self.action_delay_steps,
               "n_prepose": self.n_prepose, "n_action_clamped": self.n_clamped,
               "ramp_alpha": round(self._alpha, 3),
               "obs_dim": self.policy.obs_dim,
               "obs_valid": None if self.last_meta is None else bool(self.last_meta.valid),
               "obs_reasons": [] if self.last_meta is None else list(self.last_meta.reasons),
               "height_scan_source": self._scan_source,
               "action_perm": self.action_perm.tolist()}
        out.update(self.obs.stats())
        return out
