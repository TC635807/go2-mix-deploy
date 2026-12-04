#!/usr/bin/env python3
"""回归：parkour 三支路策略的 numpy 后端 + 460 维观测契约。

三条断言：
1. 布局自洽：段边界连续、总长 460、扫描 17x11、动作 12。
2. 腿序置换是合法排列，且 ``to_robot`` 与 ``action_perm`` 互逆。
3. 固定输入的动作用黄金值比对（权重或前向实现被改动会立刻红）。

黄金值来自 ``runs/policy_s0_full.npz`` 在 2026-11-21 的前向：
    [-0.462178, 0.317058, 0.21561, 0.065359, 0.610947, 0.271651,
     -0.274841, 0.337827, 0.233938, 0.25895, 0.524139, 0.07747]
torch 侧逐位对账见 MixControler4go2/analysis/verify_numpy_parity.py（最大差 4.9e-7）。
"""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ros2_controller.parkour import ParkourPolicy  # noqa: E402

NPZ = os.environ.get("PARKOUR_NPZ",
                     "/home/tc63/Issac Lab/MixControler4go2/runs/policy_s0_full.npz")
GOLDEN = np.array([-0.462178, 0.317058, 0.21561, 0.065359, 0.610947, 0.271651,
                   -0.274841, 0.337827, 0.233938, 0.25895, 0.524139, 0.07747])


def _golden_obs() -> np.ndarray:
    rng = np.random.default_rng(20261121)
    o = np.zeros(460)
    o[0:3] = rng.normal(0, 0.3, 3)
    o[3:6] = rng.normal(0, 0.2, 3)
    o[6:9] = [0.02, -0.01, -0.9997]
    o[9:12] = [1.2, 0.0, -0.2]
    o[12:24] = rng.normal(0, 0.15, 12)
    o[24:36] = rng.normal(0, 0.4, 12)
    o[36:48] = rng.normal(0, 0.2, 12)
    o[48:235] = np.clip(rng.normal(0.02, 0.06, 187), -1.75, 1.75)
    o[235:422] = (rng.random(187) > 0.15).astype(float)
    ph = np.array([0, np.pi, np.pi, 0]) + 0.7
    o[422:426] = np.cos(ph)
    o[426:430] = np.sin(ph)
    o[430:446] = rng.normal(0, 0.7, 16)
    o[446:452] = [0.8, 0.05, 0.03, 0.04, 0.04, 0.04]
    o[452:460] = [0.24, 1.39, 0.25, -1.39, 0.45, 2.85, 0.45, -2.85]
    return o


def test_layout_self_consistent(pol) -> None:
    lay = pol.layout
    assert lay.obs_dim == 460, lay.obs_dim
    cur = 0
    for s in lay.segments:
        assert int(s["start"]) == cur, "段 %s 起点 %s != %d" % (s["name"], s["start"], cur)
        cur += int(s["len"])
    assert cur == 460, cur
    assert pol.scan_nx * pol.scan_ny == 187
    assert pol.action_dim == 12


def test_perm_is_bijection(pol) -> None:
    perm = pol.action_perm
    assert sorted(perm.tolist()) == list(range(12)), perm.tolist()
    # to_robot 与 action_perm 互逆
    a = np.arange(12, dtype=float)
    r = pol.to_robot(a)
    assert np.array_equal(r[perm], a)
    back = np.empty(12)
    back[perm] = r
    assert np.array_equal(back, a)


def test_golden_action(pol) -> None:
    a = pol.batch(_golden_obs()[None, :])[0]
    err = float(np.abs(a - GOLDEN).max())
    assert err < 1e-5, "动作偏离黄金值 %.3e: %s" % (err, np.round(a, 6))
    lat = pol.latent(_golden_obs()[None, :])[0]
    assert abs(float(np.linalg.norm(lat)) - 3.4693) < 1e-3


def test_rejects_bad_shapes(pol) -> None:
    try:
        pol.batch(np.zeros((1, 459)))
    except ValueError:
        pass
    else:
        raise AssertionError("obs 维度不对时必须报错")


def main() -> int:
    if not os.path.isfile(NPZ):
        print("[skip] 找不到 %s" % NPZ)
        return 0
    pol = ParkourPolicy.from_npz(NPZ)
    cases = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    bad = 0
    for name, fn in cases:
        try:
            fn(pol)
            print("  ok   %s" % name)
        except Exception as exc:  # noqa: BLE001
            bad += 1
            print("  FAIL %s: %s" % (name, exc))
    print("[parkour-port] %d/%d" % (len(cases) - bad, len(cases)))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
