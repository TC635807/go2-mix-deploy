<div align="center">

# `go2-mix-deploy`

**Unitree Go2 (+ Z1) 零样本 MuJoCo / ROS 2 运控与零先验解耦具身移动操作栈**

[![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Lyrical-22314E?style=flat-square&logo=ros)](https://docs.ros.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-500Hz%20Sim-0F766E?style=flat-square)](https://mujoco.org/)
[![Inference](https://img.shields.io/badge/Inference-Pure%20NumPy%20%3C0.3ms-2563EB?style=flat-square)](#1-系统架构与核心特性)
[![Train Repo](https://img.shields.io/badge/Train%20Repo-go2--mix--train-76B900?style=flat-square)](https://github.com/TC635807/go2-mix-train)

*50 Hz 双专家运控路由 (`TerrainSkillRouterV2`) · 500 Hz 全身站立 (`StanceQPWBC`) · 10 Hz 非阻塞反应式具身操作 (`embodied_arch v2`)*

</div>

---

## 1 系统架构与核心特性

本仓库是 [TC635807/go2-mix-train](https://github.com/TC635807/go2-mix-train) 的配套部署与具身移动操作控制栈，支持 **MuJoCo 仿真与 Unitree Go2 真机同一套代码、同一张 ROS 2 节点图零样本迁移**，并向上扩展为**零场景先验、解耦反应式的 Go2 + Z1 移动操作架构**：

<p align="center">
  <img src="docs/assets/16_embodied_4layer_arch.svg" alt="Go2 + Z1 零先验解耦具身移动操作架构" width="96%"/>
</p>

### 1.1 底层运控与 ROS 2 同构控制栈（`ros2_controller/` · `signal_io/`）
- **① 目标点导航层 (`navigator.py`)**：位于 `(vx, vy, wz)` 之上的零建图闭环导航（Pure Pursuit `1.5 m` 前瞻 + 地形感知包络 + Stall-Break 脱困），支持 `--goal` / `--waypoints` 与 `/goal_pose`。
- **② 地形技能路由 (`skill_router.py`)**：检测前向 `25×17` 高程图深坑与孤岛特征，常规地形 **0.0% 误切率**，遇稀疏梅花桩平滑切换双专家。
- **③ 极速纯 NumPy 推理 (`mix_v2.py`)**：零 PyTorch/JAX 运行时依赖，单线程 `< 0.3 ms/拍`，严格对齐 `1075` 维观测、`kp=20 / kd=1` 与 1 拍延迟；支持 `go2_mix_dual` 与 `go2_expert_z1_armstance_v3.npz`。
- **④ 500 Hz 全身站立 QP-WBC (`stance_wbc.py`)**：免训练 Sim2Real 控制器，24-DoF 耦合微分 IK + `mju_boxQP` 摩擦锥足底力优化 + `ArmWrenchObserver` 关节力矩残差无传感力估。
- **⑤ 健康分级与安全监督 (`health.py` & `safety.py`)**：500 Hz 零阶保持下发 `/lowcmd`（CRC32），监测断流/NaN/倾角/过温（L0–L3）并执行 `track → crouch → damping → estop` 分级保护。

### 1.2 上层零先验解耦具身智能（`embodied_arch v2`）
- **独立共享信念库 (`belief_store.py`)**：`TargetBelief` 为每条感知观测维护空间不确定度 `pos_std_m` 并采用**逆方差加权融合**（近距深度 `0.8 cm` 自动主导覆盖远距 VLM `6.8 cm`），彻底打破 6 层串行级联误差放大。
- **非阻塞 Tick 反应式行为树 (`reactive_skills.py` & `behavior_tree.py`)**：`ReactiveNavigate` / `ReactiveApproach` / `ReactivePick` / `ReactivePlace` 每 `0.10 s` 推进并交出控制权，受 `RobotUpright` 实时守卫与 `Timeout` 抢占，配合 `VLMTaskPlanner` Inner-Monologue 诊断重规划。
- **PGO 闭环 SLAM + 巡航/贴靠分层精确 OBB 避障 (`perception_map.py` & `se2_planner.py`)**：退化感知扫描匹配 + 旋转不变回环与 SE(2) PGO；贴靠态采用亚栅格真实底盘矩形距离 `exact_docking_clearance()` + `0.30 s` 短前瞻，消除 `10–15 cm` 空气墙；前沿探索抵达每站自动执行 360° 全景环视。
- **眼在手精定位与无扰模式门禁 (`manipulation_skills.py` & `mode_guard.py`)**：`pre-grasp` 处零 VLM 近距深度精定位 `refine_from_closeup_depth()`（自动剔除自夹爪像素）；`ModeGuard` 统一单轨 6D 导纳、`BumplessSegment` 从实测 `fk(q_meas)` 起步、40 ms 持续碰撞滤波，以及行走前强制收臂退出 WBC。

---

## 2 闭环实测基准

### 2.1 Go2 + Z1 零先验具身移动操作（纯接触摩擦 `model.neq == 0`）

| 测试场景 | 条件与挑战 | 状态 | 耗时 | 关键实测指标 |
| :--- | :--- | :---: | :---: | :--- |
| **随机自然语言取放 (`seed=42`)** | 随机站位/高台/托盘/干扰箱，端到端 NL | **一次成功** | **20.87 s** | 零重试/零重规划；`q_grip=-1.063`；落点距托盘中心 **`4.7 cm`**；最大倾角 `9.42°` |
| **随机自然语言取放 (`seed=43`)** | 随机布局端到端 NL | **一次成功** | **19.77 s** | 零重试/零重规划；`q_grip=-0.931`；落点距托盘中心 **`8.9 cm`**；最大倾角 `10.31°` |
| **工业厂区绕障配送 (`factory_delivery`)** | 8×6.4 m 封闭厂房 + 4 处货架/木箱 + **4% 里程计漂移** + 0.45 kg 重货箱 + 遮挡探索 | **一次成功** | **43.68 s** | 一次贴靠 `r=0.64 m, ik=0.001 m`；11,078 点眼在手精定位修正 2.0 cm；`q_grip=-1.138`；SLAM 闭环误差 `2.5 cm`；第 1 前沿点 360° 发现卸货垫并轻触释放（`6.5 N`） |

### 2.2 纯四足复杂地形闭环导航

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

### 3.1 核心单元测试
```bash
# 具身移动操作核心测试（16 项：BeliefStore / ModeGuard / OBB 贴靠 / BT / Grasp / VLM / QP-WBC）
.venv/bin/python -m unittest \
  tests/test_decoupled_arch.py \
  tests/test_bt_and_planner.py \
  tests/test_perception_grasp.py \
  tests/test_vlm_planner.py \
  tests/test_stance_wbc.py -v

# 导航与底层安全测试
.venv/bin/python -m unittest tests/test_navigator.py tests/test_health.py tests/test_safety.py -v
```

### 3.2 Go2 + Z1 零先验端到端评测与三视图录屏
```bash
# 1. 随机环境自然语言取放评测（支持 --video 三视图录屏）
PYTHONPATH=. .venv/bin/python scripts/eval_nl_random_tasks.py \
  --seed 42 --trials 2 --timeout 85 --video logs/demo_decoupled_seed42.mp4

# 2. 工业厂区绕障配送（4% 里程计漂移 + PGO SLAM + 10 fps 三视图视频）
PYTHONPATH=. .venv/bin/python scripts/eval_embodied_slam_video.py --task factory
```

### 3.3 ROS 2 双进程闭环仿真 + 目标点导航（纯四足）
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

### 3.4 真机 Go2 安全起手（`real_ros`）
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

---

## 4 仓库结构与技术文档

```text
go2-mix-deploy/
├── embodied_arch/               # 零先验解耦具身移动操作栈：
│   │                            #   belief_store.py / mode_guard.py / reactive_skills.py / vlm_planner.py
│   │                            #   perception_map.py / slam_backend.py / se2_planner.py / manipulation_skills.py
├── ros2_controller/             # 核心控制栈：navigator.py / skill_router.py / mix_v2.py / stance_wbc.py / z1_arm.py / health.py / safety.py
│   └── policies/                # 已部署策略 .npz（rough / stones / heavy10kg / z1_armstance_v3）
├── signal_io/                   # 500 Hz 节点循环、ROS 2 / UDP / DDS 传输层、感知与里程计
├── sim_env/                     # MuJoCo 仿真封装、Go2+Z1 模型与复杂地形 / 梅花桩场景 XML
├── locomanip/                   # 场景构建与 VLM 语义规划辅助接口
├── config/go2_sim.json          # IO / 机型 / 策略档位与安全配置
├── ros2_ws/                     # unitree_go 消息包与 ROS 2 launch
├── docker/                      # 真机 Ubuntu 22.04 + ROS 2 Humble 容器与预检脚本
├── scripts/                     # 启动、真机自检、随机/厂区评测与可视化观察器脚本
├── tests/                       # 解耦架构、BT/规划、视觉抓取、VLM、QP-WBC、导航与安全测试
└── docs/                        # 架构文档、图文 PDF、SVG 与 Draw.io 完整系统架构图
```

| 技术文档 | Markdown / 源文件 | 图文 PDF |
| :--- | :---: | :---: |
| **部署架构与控制导航系统**（解耦移动操作架构、ROS 2 5 节点图、QP-WBC 与实测） | [部署架构与控制导航系统.md](docs/部署架构与控制导航系统.md) | [部署架构与控制导航系统.pdf](docs/部署架构与控制导航系统.pdf) |
| **仿真部署与真机运维手册**（启动速查、真机四步起手、健康分级与排障） | [仿真部署与真机运维手册.md](docs/仿真部署与真机运维手册.md) | [仿真部署与真机运维手册.pdf](docs/仿真部署与真机运维手册.pdf) |
| **完整系统架构图（Draw.io 3 页全集）** | [`docs/Go2_Mix_完整系统架构图.drawio`](docs/Go2_Mix_完整系统架构图.drawio) | — |
