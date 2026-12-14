# 海上多无人机主动测量与准时交付

[English README](README.md)

本项目面向海上锚系浮标数据的多无人机协同采集与准时回传，采用**岸站集中决策、连续坐标航路点飞行、事件驱动双轮连续任务、共享循环 PPO（GRU）以及训练期跨机观测价值反事实辅助监督**的单一主线架构。

## 当前实现与验证状态

| 模块 | 当前状态 | 说明 |
| --- | --- | --- |
| 连续物理模型（旋翼推进、风场、系泊浮标、定向链路、逐包精确时刻传输） | **已实现并通过审计回归测试** | 连续航段长度、时间与能耗与岸站地图存储格长完全解耦；`AbsoluteOUPath` 保证外生风场、浮标与链路残差对任意事件时间切分严格不变。 |
| 岸站时空概率地图（`GP-Kalman` 风/链路残差 + `EKF` 浮标位置） | **已实现并通过审计回归测试** | 仅使用公开先验与到岸观测；确认无导频时绝不伪造为 `0 dB`。 |
| 事件驱动双轮连续任务环境、精确时刻逐包账本与 Top-K 联合候选筛选 | **已实现并通过审计回归测试** | 跨轮次共享绝对时钟、物理世界、地图、机载缓存、绝对截止期与在途消息；批量上传按各包真实完成时刻独立结算；决策/发送/到机/锁定/起飞时刻显式解耦且机载 `FallbackPlan` 零泄漏；候选亚米级统一规范键；唯一团队奖励为首次准时到岸的加权比特之和（`gamma = 1.0`）。 |
| 共享循环 PPO（`GRU` 主干 + 按机语义候选策略头 + `V(h)`）与训练期反事实辅助头 `f(u, a)` | **已完成实现、回归测试与小样本冒烟验证** | 已验证指定单条消息到岸前分叉、到岸前因果隐蔽性、真实端到端正/零/负反事实标签、主轨迹策略随机流隔离、截断自举 `V(h_T)`、共享编码器梯度流、检查点保存加载与含候选筛选计时的纯在线推理。**尚未启动正式长训练，不宣称已取得 PPO 性能收益。** |
| 历史帧制验证证据（`E01`–`E08`）与署名清理映射表 | **原样保留并独立核验通过** | `docs/experiments/results/E01`–`E08` 与 `paper-iteration/` 原始文件未作任何改动，由 `scripts/verify_historical_results.py` 完成离线数据与 Git 对象双重独立核验。 |

初版方案中已废弃的算法与接口（`POMCPOW` 在线粒子树搜索、`HGT` 异构图编码与搜索价值头、仅提议动作的旧 PPO、在线规划生成式模型、旧需求预测与区域刷新评分、1% 任务/幸存机风险预算及四邻接逐格运动环境）已从当前代码树彻底移除。

## 仓库目录结构

- `src/maritime_uav/core/`：终版核心数据类型（连续坐标 `Point2D`、`ShoreDecisionView`、`JointCandidate`、`FallbackPlan`、`ProbeSpec`、`PacketTransferEvent`、三态观测、确定性同刻事件优先级）与异常。
- `src/maritime_uav/physics/`：连续坐标物理世界、`AbsoluteOUPath` 事件切分不变外生过程、旋翼功率、空间相关风场、有界浮标运动、自由空间与残差链路、稳定键确定性 RNG 流。
- `src/maritime_uav/sensing/`：雷达几何与固定速率通信时隙记账。
- `src/maritime_uav/mapping/`：岸站 `SpatiotemporalBeliefMap`、公开 `MapPrior` 及机上公开雷达波束对准。
- `src/maritime_uav/env/`：`EventMissionConfig`、`PacketLedger`、`JointCandidateGenerator`（亚米级统一规范 ID 与 Top-K 筛选）与 `EventDrivenMissionEnv`。
- `src/maritime_uav/learning/`：纯公开零泄漏特征提取（`candidate_feature_dim`）、`SharedRecurrentActorCritic`、指定消息到岸前配对反事实分支评估（`I(h, a)` 与 `Δ(h)` 分解）、`RecurrentPPOTrainer`、纯推理入口及共用同一环境的固定对照规则。
- `src/maritime_uav/reproducibility/`：历史 `E01`–`E08` 归档与 51 条清理后提交映射表的离线 + Git 对象双重独立核验器。
- `configs/`：`configs/base.yaml`、`configs/scenarios/two_round_default.yaml`、`configs/learning/recurrent_ppo.yaml`。
- `scripts/`：历史结果核验、双轮小样本冒烟（普通 PPO / 辅助组）和纯推理命令行入口。
- `docs/`：架构、假设、接口、物理、测试、历史实验索引与结果、以及提交引用迁移资料。
- `paper-iteration/`：保留的论文手稿（`manuscript.md`、`manuscript.docx`）。

## 可直接运行的命令

### 1. 安装（Python >= 3.11）

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev,learning]"
```

### 2. 运行全量测试

```bash
python -m pytest -v
```

### 3. 核验历史 `E01`–`E08` 归档与提交映射

```bash
python scripts/verify_historical_results.py
```

### 4. 双轮小样本冒烟验证（普通循环 PPO）

```bash
python scripts/run_two_round_smoke.py --config configs/scenarios/two_round_default.yaml --ppo-config configs/learning/recurrent_ppo.yaml --episodes 2 --seed 42
```

### 5. 双轮小样本冒烟验证（含训练期反事实辅助头）

```bash
python scripts/run_two_round_smoke.py --config configs/scenarios/two_round_default.yaml --ppo-config configs/learning/recurrent_ppo.yaml --aux-head --episodes 2 --seed 42 --save-checkpoint outputs/smoke_aux.pt
```

### 6. 纯在线推理（自动剥离辅助头、零反事实分支）

```bash
python scripts/run_inference.py --config configs/scenarios/two_round_default.yaml --checkpoint outputs/smoke_aux.pt --seed 42
```

## 文档导航

- [架构说明](docs/architecture.md)
- [建模假设](docs/assumptions.md)
- [模块接口](docs/interfaces.md)
- [物理模型](docs/physics.md)
- [测试说明](docs/testing.md)
- [历史实验索引（`E01`–`E08`）](docs/experiments/README.md)
- [提交迁移与复现说明](docs/reproducibility/README.md)
- [参考文献](docs/references.md) 与 [许可说明](docs/licensing.md)
