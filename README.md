<div align="center">

# `go2-mix-deploy`

**Unitree Go2 零样本 MuJoCo / ROS 2 部署与目标点导航控制栈**

[![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Lyrical-22314E?style=flat-square&logo=ros)](https://docs.ros.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-500Hz%20Sim-0F766E?style=flat-square)](https://mujoco.org/)
[![Inference](https://img.shields.io/badge/Inference-Pure%20NumPy%20%3C0.3ms-2563EB?style=flat-square)](#1-系统架构与核心特性)
[![Train Repo](https://img.shields.io/badge/Train%20Repo-go2--mix--train-76B900?style=flat-square)](https://github.com/TC635807/go2-mix-train)

*目标点导航层 (`GoalNavigator`) · 双专家路由 (`TerrainSkillRouterV2`) · 50/500 Hz 仿真/真机同构控制与安全监督*

</div>

---

## 1 系统架构与核心特性

本仓库是 [TC635807/go2-mix-train](https://github.com/TC635807/go2-mix-train) 的配套部署与控制栈，实现 **MuJoCo 仿真与 Unitree Go2 真机同一套代码、同一张 ROS 2 节点图、零样本直接迁移**：

<p align="center">
  <img src="docs/assets/12_v3_dual_expert_router.svg" alt="四层闭环部署架构" width="94%"/>
</p>

- **① 目标点导航层 (`ros2_controller/navigator.py`)**：位于 `(vx, vy, wz)` 之上的零建图闭环导航层，集成 **Pure Pursuit 航段前瞻（1.5 m）**、**地形感知速度包络与坑前预警减速**、以及 **Stall-Break 脱困脉冲**，支持 CLI `--goal` / `--waypoints` 与 ROS 2 `/goal_pose` 动态发点。
- **② 地形-动作技能路由 (`ros2_controller/skill_router.py`)**：实时检测前向 `25×17` 高程图的深坑 + 孤岛特征，在常规地形保持 **0.0% 误切率**，遇到稀疏梅花桩时通过非对称迟滞与 `0.10 s` 线性动作混合无缝切换双专家。
- **③ 极速纯 NumPy 策略推理 (`ros2_controller/mix_v2.py`)**：零 PyTorch / JAX 运行时依赖，单线程 BLAS 推理 `< 0.3 ms/拍`，严格对齐 `1075` 维观测、`kp=20 / kd=1` 与 1 拍延迟。
- **④ 健康分级与安全监督 (`health.py` & `safety.py`)**：500 Hz 零阶保持下发 `/lowcmd`，监测断流 / NaN / 倾角 / 电机温度与故障码（L0–L3），执行 `track → crouch → damping → estop` 分级保护与退出 100 ms 阻尼收尾。

---

## 2 闭环实测表现

<p align="center">
  <img src="docs/assets/15_stones_full_clear_frames.png" alt="30x30cm 困难梅花桩平台到平台全程通关" width="94%"/>
</p>

| 闭环测试场景 | 目标设定 | 摔倒 | 结果 | 路由状态 |
| :--- | :--- | :---: | :--- | :---: |
| **平地多路点 L 形大转向** (`flat`) | `(2.5,0) → (2.5,2.0) → (0.8,2.0, yaw=π)` | 否 | **到达** (`16.98 s`, `dist = 0.18 m`) | `stones 0.0%` (`sw=0`) |
| **11 cm 楼梯斜向导航** (`wide_h110`) | `(3.6, 0.7)` | 否 | **到达** (`8.78 s`, `dist = 0.25 m`, `vx = 96.1%`) | `stones 0.0%` (`sw=0`) |
| **30×30 cm 困难梅花桩全长** (`stepping_stones_hard`) | 对面绿色平台 `(8.80, 0.0)`（跨 15 排 16 cm 缝桩） | **否** | **到达** (`27.54 s`, `dist = 0.14 m`, `y = +0.01 m`) | **`ROUGH→STONES→ROUGH` (`sw=2`)** |

---

## 3 快速开始

### 3.1 ROS 2 双进程闭环仿真 + 目标点导航
```bash
# 终端 1：启动 500 Hz MuJoCo 仿真并发布 /lowstate、/go2/odom、/go2/lidar/points
scripts/run_with_ros2.sh sim_env/run_sim.py \
  --target sim_ros --terrain stepping_stones_hard \
  --publish-sensors --viewer --duration 60

# 终端 2：启动双专家路由 + 目标点导航层（策略档 go2_mix_dual）
scripts/run_with_ros2.sh ros2_controller/run_controller.py \
  --target sim_ros --controller policy --policy-profile go2_mix_dual \
  --scan topic --goal 8.8 0.0 --goal-topic /goal_pose --duration 60
```

动态发布新目标点（任意终端）：
```bash
ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: 'odom'}, pose: {position: {x: 3.6, y: 0.7, z: 0.0}}}"
```

### 3.2 真机 Go2 安全起手（`real_ros`）
```bash
# 1. 只读自检（确认 /lowstate ≈ 500 Hz、12 电机正常）
scripts/run_with_ros2.sh scripts/go2_real_check.py --target real_ros --duration 5

# 2. 吊起后遥控器 L2+R2 释放官方运控，依次验证 zero -> stand
scripts/run_with_ros2.sh ros2_controller/run_controller.py --target real_ros --controller zero --duration 10
scripts/run_with_ros2.sh ros2_controller/run_controller.py --target real_ros --controller stand --duration 15

# 3. 落地策略运行（先平地安全档 --scan leg_fk，再切真感知 --scan topic）
scripts/run_with_ros2.sh ros2_controller/run_controller.py \
  --target real_ros --controller policy --policy-profile go2_mix_dual \
  --scan leg_fk --cmd 0.3 0.0 0.0 --duration 15
```

### 3.3 单元测试
```bash
.venv/bin/python -m unittest tests/test_navigator.py tests/test_health.py tests/test_safety.py -v
```

---

## 4 仓库结构与文档

```text
go2-mix-deploy/
├── ros2_controller/             # 核心控制栈：navigator.py / skill_router.py / mix_v2.py / health.py / safety.py
│   └── policies/                # 已部署双专家 .npz（go2_expert_rough_v1_3k.npz / go2_expert_stones_v1.npz）
├── signal_io/                   # 500 Hz 节点循环、ROS 2 / UDP / DDS 传输层、感知与里程计
├── sim_env/                     # MuJoCo 仿真封装与复杂地形 / 梅花桩场景 XML
├── config/go2_sim.json          # IO / 机型 / 策略档位 (go2_mix_dual / go2_mix_v2) 与安全配置
├── ros2_ws/                     # unitree_go 消息包与 ROS 2 launch
├── docker/                      # 真机 Ubuntu 22.04 + ROS 2 Humble 容器与预检脚本
├── scripts/                     # 启动、真机自检、评测与可视化观察器脚本
├── tests/                       # 导航、健康、安全、控制环与渲染单元测试
└── docs/                        # 精简核心文档、图文 PDF 与 .drawnix 架构源文件
```

| 技术文档 | Markdown | 图文 PDF |
| :--- | :---: | :---: |
| **部署架构与控制导航系统**（四层架构、ROS 2 节点图、双专家路由与实测） | [部署架构与控制导航系统.md](docs/部署架构与控制导航系统.md) | [部署架构与控制导航系统.pdf](docs/部署架构与控制导航系统.pdf) |
| **仿真部署与真机运维手册**（启动速查、真机四步起手、健康分级与排障） | [仿真部署与真机运维手册.md](docs/仿真部署与真机运维手册.md) | [仿真部署与真机运维手册.pdf](docs/仿真部署与真机运维手册.pdf) |
| **架构图源文件（Drawnix）** | `docs/系统架构图.drawnix` · `docs/ros2节点图.drawnix` | — |
