# 面向海上无人机的任务驱动主动建图与协同规划

无人机可以花费时间和能量，去刷新未来任务会用到的区域。研究问题是：这段绕路能否通过改善后续路径、通信调度和多机分工，提高长期交付收益。绕路不应靠“进入指定格子就发放额外奖励”来制造。

仓库名：`maritime-uav-active-mapping`。Python 包名：`maritime_uav`。

英文名称：Task-Driven Active Mapping and Cooperative Planning for Maritime UAVs。

## 当前状态

**二维栅格运动、物理模型、分阶段感知和交付、共享概率地图、路线需求预测、显式分支世界模型、一组配对的主动刷新检查，以及有限预算的粒子搜索已经实现。** 两架无人机可以重置并同步执行四邻接步。物理模式推进共同时钟、风场、浮标位置、推进能耗、局部空速检查，以及浮标到无人机和无人机到岸站的有向链路。任务模式增加带时间戳的风、雷达和导频测量，浮标采集、机上缓存和岸站交付。收益只统计完整且准时到岸的重要性加权比特。地图为两机维护一份后验：风场和链路残差使用时空 Kalman 滤波，每个浮标使用 EKF。路线需求标明未来哪项任务会在哪一步使用哪个格子的哪类信息。它不是进入格子的奖励。搜索分支重放同一套任务转移，不接触真实环境。它也可以从当前后验和显式给出的浮标能量假设开始。一个封闭场景比较直达交付、融合新导频之后的绕路，以及飞过同一路径但决策不使用该导频的绕路。另一个可手算的小场景让一份已经在缓存中的数据包，和一份链路成败未知的浮标数据包，竞争同一次服务机会。在这个设定里，融合导频的绕路交付浮标数据包，屏蔽导频的绕路没有交付。前一个场景仍然没有额外的准时交付。搜索读取公开后验和显式给出的浮标能量假设。它不评估任务风险。学习算法尚未实现。

公开仓库：https://github.com/ISAAC558345/maritime-uav-active-mapping

## 已验证的命令

下列命令使用 Python 3.13 实际运行过。包要求 Python 3.11 或更高版本；验证这台机器时没有 3.11 解释器。没有安装深度学习依赖。

```text
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -q
.venv\Scripts\python scripts\run_motion_check.py
.venv\Scripts\python scripts\run_physical_check.py
.venv\Scripts\python scripts\run_mission_check.py
.venv\Scripts\python scripts\run_active_refresh.py
```

在 Python 3.13.5 上，当前代码的 `pytest -q` 结果是 `132 passed`。`scripts/run_motion_check.py` 读取 `configs/scenarios/motion_debug.yaml`。`scripts/run_physical_check.py` 读取 `configs/scenarios/physical_debug.yaml`，种子为 0。`scripts/run_mission_check.py` 读取 `configs/scenarios/mission_debug.yaml`：第 0 步采集 `pkt_a`，第 1 步交付，收益为 `200`，原始比特为 `100`。这三个脚本都把文本写入不进入 Git 的 `outputs/`，并且都不打开窗口。物理检查连续运行两次，输出一致；任务检查在同一次进程里运行两遍，结果一致。`scripts/run_active_refresh.py` 读取 `configs/scenarios/active_refresh.yaml` 并打印配对比较。它不写文件，也不是论文结果。

## 运动规则

第 0 行在北侧。`row` 向南增加，`col` 向东增加。无人机可以停留，或向 `north`、`south`、`east`、`west` 移动一格。

两架无人机根据同一个旧位置计算目标格。`GridMaritimeEnv.check_action` 只报告问题，不推进环境。出现下列任一情况时，`step` 抛出 `IllegalActionError`，时间、位置、电量占位值和缓存都保持不变：

- 动作没有恰好包含场景中的两架无人机，或同一编号出现多次；
- 目标格越界，或进入配置中的不可通行格；
- 两机进入同一目标格；
- 两机在同一步交换位置；
- 一架停留，另一架进入它所在的格。

若没有上述冲突，一架可以进入另一架在同一步离开的格子。这是离散格点规则，不是连续间隔或飞行安全证明。

栅格模式和物理模式会拒绝感知、导频、任务服务和上传请求，不会把它们悄悄忽略。任务模式接受仍在执行任务的无人机填写这些字段。运动步数上限使 `EnvironmentStep.truncated` 为真，同时 `terminated` 仍为假；这既不是飞行失败，也不是任务成功。到达岸基站所在格不会结束任务，也不算着陆。截断之后，或第一次 `reset` 之前，再调用 `step` 会抛出 `EpisodeClosedError`。

两种模式里的 `battery_placeholder` 都是原样传递的占位记号，不是焦耳账本。`configs/scenarios/motion_debug.yaml` 是起飞后的运动测试快照：两机位于同一区域的不同格子，不表示允许从两个基地起飞。`configs/scenarios/small_grid.yaml` 仍只是路线示意，不是运行入口。物理参数写在 `physical_debug.yaml`，公式和校准状态见 [docs/physics.md](docs/physics.md)。任务时隙、传感器噪声、比特率和 SNR 门限写在 `mission_debug.yaml`。`configs/base.yaml` 中尚未确定的研究参数仍为空。

## 核心流程

区域地图及其老化 → 预测未来任务的信息需求 → 判断刷新哪些区域有价值 → 联合规划感知路线和任务分工 → 根据新观测更新地图并重新决策。

```text
观测
  → 概率地图
  → 信息需求与候选生成
  → 信念搜索 ↔ 世界模型
  → 实际动作
  → 新观测
```

调度中心保存共享地图。搜索与世界模型在模拟分支上交替进行。只有最终提交的联合动作才会作用于真实环境。结构说明见 [docs/architecture.md](docs/architecture.md)。

## 已有内容

- `GridMaritimeEnv` 中的确定性双机栅格运动，包括重置、同步步进、联合拒绝、坐标与路线校验，以及运动测试截断。
- `PhysicalMaritimeEnv` 和 `load_physical_scenario`：同样的离散运动，再加上风场、浮标、推进能耗、空速限制和有向链路。
- `PhasedMissionEnv` 和 `load_mission_scenario`：观测、导频时间、采集、缓存所有权、岸站回传、截止期，以及整步飞行失败。
- `SpatiotemporalBeliefMap`：两机共享的风场、浮标和链路后验。任务视图中的信念层仍为空，`assimilate_step` 融合返回的观测批次。
- `RouteDemandPredictor`：由候选路线和到达次数给出可解释的需求。该预测不加进交付收益。
- `ExplicitGenerativeModel` 在独立分支上重放任务转移并计算观测似然。交付收益仍然不包含需求。
- `PomcpowPlanner` 做有限预算的粒子树搜索。它根据公开后验和显式给出的浮标能量假设提交一个联合动作，不评估任务风险。学习模块仍会以 `NotImplementedError` 拒绝调用。
- 区分已确认设定、调试场景和未填写研究参数的配置模板。

`is_legal_move` 只判断共边相邻。边界、不可通行格和联合冲突由 `GridMaritimeEnv.check_action` 检查。

## 尚未实现

- 任务环境内部保存后验。观测会返回给调用者，由运行器融合。调用者可以预测需求、推进一步分支或运行有限预算搜索，任务环境不会主动调用它们。
- 风险评估、返航概率和连续安全间隔。任务风险阈值保留为 `not_assessed`。
- HGT 编码器、MLP 价值头和 PPO 候选策略。
- 训练、评估、基线与消融实验。

## 已确认的系统边界

1. 首版使用 2 架同构多旋翼无人机，飞行高度固定。
2. 任务区域划分为二维栅格。
3. 无人机只能上下左右移动到相邻格，或原地停留。斜向移动不在动作集合内。
4. 同一岸基站负责统一调度、接收数据和起降。
5. 数据流为“浮标 → 无人机缓存 → 岸基站”。
6. 首版不启用无人机之间的业务数据中继。
7. 无人机之间通过调度中心共享环境信息并协同分工。
8. 感知和通信分阶段进行：先移动，再感知，再通信。
9. 地图保存风场、具有身份的浮标位置、指定通信对象对应的链路，以及相关任务和资源状态。
10. 雷达更新浮标几何，机载传感器更新风场，通信导频或反馈更新具体链路。
11. 浮标锚点已知，实际位置在锚点附近动态变化。
12. 各图层分别记录估计值、不确定性、观测时间和观测来源。
13. 再次取得有效观测时，只刷新对应记录，不把整格全部状态设为完全准确。
14. 多条候选任务路线与历史访问统计共同预测未来的区域信息需求。
15. 允许专门绕路、停留感知和请求短导频，并显式计入时间及相关设备能量。
16. 主目标是最大化重要性加权的准时交付比特数。只有数据到达岸基站才计交付收益。
17. 数据重要性固定。等待时间可以影响调度紧迫性，不能使同一数据包的最终权重不断增加。
18. 保留电量、截止期、返航、任务级风险和幸存机条件风险约束。
19. 任务风险主参数为 1%。幸存机条件风险阈值仍是待定参数。
20. 首版固定飞行地速、波形、扫描模板和发射功率，不增加卫星、高空平台、无线充电或三维路径规划。

二行三列的路线示意中，第 0 行在上方：

```text
1 — 3 — 2
4 — 5 — 6
```

直接路线：`1 → 3 → 2`，对应格子 `(0,0) → (0,1) → (0,2)`。

刷新路线：`1 → 4 → 5 → 6 → 2`，对应格子 `(0,0) → (1,0) → (1,1) → (1,2) → (0,2)`。

这些标签不是按行优先重新编号的结果。时序、指标和未定参数见 [docs/assumptions.md](docs/assumptions.md)。

## 目录职责

| 路径 | 职责 |
| --- | --- |
| `configs/` | 已确认设定、调试建议，以及尚未填写的模型与规划参数。 |
| `src/maritime_uav/core/` | 共享数据类型与协议。 |
| `src/maritime_uav/envs/` | 栅格运动、物理环境和分阶段任务。 |
| `src/maritime_uav/physics/` | 坐标、风场、浮标、旋翼功率和链路。 |
| `src/maritime_uav/sensing/` | 未来的分阶段通感记录。目前只有说明。 |
| `src/maritime_uav/mapping/` | 风场和链路的 GP–Kalman，浮标位置的 EKF。 |
| `src/maritime_uav/demand/` | 由路线和到达次数显式计算的信息需求。该预测不是访问奖励。 |
| `src/maritime_uav/world_models/` | 从场景初值或对齐后验开始的独立任务推演，以及观测似然。 |
| `src/maritime_uav/experiments/` | 配对的主动刷新比较，以及可手算的信息价值比较。两者都不是信念搜索求解器。 |
| `src/maritime_uav/planners/` | 有限预算的加权粒子搜索。它提交一个联合动作，不评估风险。 |
| `src/maritime_uav/models/` | HGT 编码器与 MLP 价值头。目前只有骨架。 |
| `src/maritime_uav/policies/` | PPO 候选策略。目前只有骨架。 |
| `src/maritime_uav/safety/` | 风险、返航和资源约束。目前只有骨架。 |
| `src/maritime_uav/runners/` | 已提交步之间的信念更新。训练和评估仍在后面。 |
| `src/maritime_uav/utils/` | 未来的编号、随机种子和配置合并。 |
| `scripts/` | 无界面的运动、物理、任务和主动刷新检查。 |
| `tests/` | 运动、物理、任务交付、概率地图、需求预测、世界模型、主动刷新、粒子搜索和信息价值测试。学习和风险概率尚未测试。 |
| `docs/` | 架构、接口、假设、测试、参考资料和许可。 |

`physics/` 和 `sensing/` 可以导入。`runners/` 和 `utils/` 目前只有说明，还不是可导入的包。

## 依赖设计

Python 最低版本为 3.11。本仓库是新建项目，没有需要保留的更低版本约束。

`pyproject.toml` 是依赖声明的入口：

- 基础依赖：NumPy 与 PyYAML，供物理模型和场景加载使用。
- 可选 `learning` 依赖：PyTorch，供以后的编码器和 PPO 候选策略使用。
- 可选 `dev` 依赖：pytest。

导入路径不会加载 PyTorch，也没有锁文件。参考仓库中的历史版本不会照搬，说明见 [docs/references.md](docs/references.md)。

`load_motion_scenario`、`load_physical_scenario` 和 `load_mission_scenario` 各自读取一个场景文件。按基础配置、场景、模型、规划器顺序做深度合并的加载器仍未实现。匹配 `configs/local*.yaml` 的本地覆盖文件不进入版本控制。

## 后续开发顺序

第 1 至第 8 步已经实现。第 9 步和第 10 步尚未实现。

1. 二维栅格环境。已实现，并包含坐标、路线和联合动作检查。
2. 动态环境与物理模型。已按 [docs/physics.md](docs/physics.md) 中的验收模型实现。
3. 分阶段通感与数据交付。已在 `PhasedMissionEnv` 中实现。调试路径在第 0 步采集，第 1 步交付。
4. 概率地图、老化及共享。已在 `SpatiotemporalBeliefMap` 中实现。任务环境返回的信念层仍为空，`assimilate_step` 根据观测批次生成下一次决策的后验。
5. 未来区域信息需求预测。已在 `RouteDemandPredictor` 中实现。格子记录写明任务、步号、图层和对象。它不判断绕路是否值得。
6. 可采样世界模型。已在 `ExplicitGenerativeModel` 中实现。分支使用任务转移，不接触真实环境。它可以从场景初值或对齐后的后验开始。它不判断绕路是否值得。
7. 主动绕路的小规模机制验证。已实现为 `active_refresh.yaml` 中的配对比较。两个绕路组调用同一个后验决策。公平的直行时刻表也可以服务第二个数据包。这不是 POMCPOW。
8. POMCPOW 式信念搜索。已实现为带观测渐进扩展的有限预算粒子树。核对场景是 `mission_debug.yaml`。任务风险仍是 `not_assessed`。
9. HGT 与 PPO 候选引导。
10. 系统集成、基线与消融实验。

## 参考项目与致谢

模块划分借鉴 MAPPO 的 `on-policy` 仓库、Heterogeneous Graph Transformer 的 `pyHGT` 仓库，以及 Julia 的 `POMCPOW.jl` 仓库。本轮未复制第三方算法源码。阅读范围和借鉴说明见 [docs/references.md](docs/references.md)。

本项目的论文题目、作者和 DOI 尚未提供。公开仓库地址是 https://github.com/ISAAC558345/maritime-uav-active-mapping 。

## 许可状态

项目许可尚未选择，也没有指定版权人。见 [docs/licensing.md](docs/licensing.md)。

## 仓库范围

源代码、配置模板、上述长期文档、未来的测试和参考说明属于本仓库。聊天记录、提示词、审查报告、交接笔记、每日日志和原始运行输出不属于本仓库。以后如果需要单独存放这些材料，应放在本仓库旁边的目录中，而不是放进本仓库。本轮没有创建该目录，研究代码也不依赖它。

接口与后续测试说明：[docs/interfaces.md](docs/interfaces.md)，[docs/testing.md](docs/testing.md)。
