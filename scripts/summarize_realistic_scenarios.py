#!/usr/bin/env python3
"""Render the machine-generated tables of BENCHMARK_REPORT.md from summary.json.

This is a helper for the human-written analysis: it never invents results, it only
formats the JSON produced by ``scripts/eval_realistic_scenarios.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fmt(v, nd=2):
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "是" if v else "否"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def asset_table(reports) -> str:
    seen = {}
    for r in reports:
        for o in r.get("objects", []) or []:
            key = o["model_name"]
            if key not in seen:
                seen[key] = o
    lines = [
        "| GSO 模型 | 原始尺寸 (m) | 缩放后尺寸 (m) | 缩放比 | V-HACD 碰撞网格 | 质量 (kg) |",
        "|---|---|---|---|---|---|",
    ]
    for name, o in seen.items():
        orig = " × ".join(f"{v:.3f}" for v in o["size_xyz_m"])
        scal = " × ".join(f"{v:.3f}" for v in o["scaled_size_xyz_m"])
        lines.append(
            f"| `{name}` | {orig} | {scal} | {o['scale']:.3f} | {o['collision_mesh_count']} | {o['mass_kg']:.2f} |"
        )
    return "\n".join(lines)


def metrics_table(reports) -> str:
    lines = [
        "| 场景 | BT 成功 | 物理达标 | 关键专项指标 | 仿真时长 (s) | 墙钟 (s) | 摔倒 | 最大倾角 (°) | SLAM 最大误差 (m) | VLM 调用 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        name = r["scenario"]
        extra = []
        if r.get("audit", {}).get("human_event_fired") is not None and r.get("human_event_fired") is not None:
            extra.append(f"人类事件={'触发' if r['human_event_fired'] else '未触发'}")
        if r.get("door_angle_deg") is not None:
            extra.append(f"门角={r['door_angle_deg']:.1f}°")
        if r.get("cone_inspected") is not None:
            extra.append(f"巡检={'是' if r['cone_inspected'] else '否'}")
        if r.get("tall_table_overhang_hit") is not None:
            extra.append(f"悬挑碰撞={'是' if r['tall_table_overhang_hit'] else '否'}")
        if r.get("bin_stable") is not None:
            extra.append(f"收纳筐稳定={'是' if r['bin_stable'] else '否'}")
        if r.get("target", {}).get("inside_bin") is not None:
            extra.append(f"入筐={'是' if r['target']['inside_bin'] else '否'}")
        if r.get("distractor_disps_cm"):
            extra.append("干扰物位移=" + ",".join(f"{k.split('_model')[0]}:{v}cm" for k, v in r["distractor_disps_cm"].items()))
        lines.append(
            f"| `{name}` | {fmt(r.get('bt_success'))} | {fmt(r.get('task_physically_satisfied'))} | "
            f"{'；'.join(extra) or '—'} | {fmt(r.get('sim_time_s'), 1)} | {fmt(r.get('wall_time_s'), 0)} | "
            f"{fmt(r.get('fallen'))} | {fmt(r.get('max_tilt_deg'))} | {fmt(r.get('max_slam_err_m'), 3)} | {r.get('vlm_calls', '—')} |"
        )
    return "\n".join(lines)


def main() -> int:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs/realistic_scenarios"
    reports = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    print("### 资产清单\n")
    print(asset_table(reports))
    print("\n### 场景指标\n")
    print(metrics_table(reports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
