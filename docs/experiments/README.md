# 历史验证实验索引（`E01`–`E08`）与当前事件制说明

本目录完整保留重构前在**历史固定帧制（16 s 步长、四邻接网格）**下完成的全部配对实验任务书与原始归档数据（`docs/experiments/results/E01`–`E08`）。所有原始数据文件（CSV、JSON、JSONL、报告）均原样保留、未做改动。

## 历史帧制归档 vs. 当前事件制代码

- **历史帧制归档（`E01`–`E08`）**：用于验证跨机观测复用、时间衰减、网格尺度、同帧雷达对准、绕行与直达交付、传感器图层分解及 `16 s / 17 s` 控制消息边界。其原始证据由独立校验脚本 `scripts/verify_historical_results.py` 核验（外键、逐包账本、关键统计量及 51 条清理后提交 SHA 映射）。
- **当前事件驱动主线**：重构后的主线代码（`src/maritime_uav/env/` 与 `src/maritime_uav/learning/`）采用**连续坐标航路点、事件驱动双轮连续任务、共享循环 PPO 与训练期反事实辅助头**，不再保留旧的逐格运行器。若需精确复跑历史帧制运行器本身，请按 `docs/reproducibility/README.md` 中的映射表在仓库外独立 `git worktree` 检出清理后的对应提交。
- **关于 `E09-A` / `E09-B`**：仅作为本地预检编号参考；当前仓库**尚未**启动正式强化学习长训练，亦未生成远端正式 RL 训练或留出集验收结果。

## 历史实验归档清单（清理后提交参考见 `docs/reproducibility/commit-map.csv`）

| 编号 | 任务书 | 归档结果 | 清理后结果提交短 SHA | 关键归档回归事实 |
| --- | --- | --- | --- | --- |
| `E01` | [E01.md](E01.md) | [results/E01/report.md](results/E01/report.md) | `a767b8c` | 1,600 行；18 s 龄期同点导频降低预测 RMSE 1.1380 dB |
| `E02` | [E02.md](E02.md) | [results/E02/report.md](results/E02/report.md) | `d75222b` | 4,800 行；210 s 龄期时跨机导频增益趋近零 |
| `E03` | [E03.md](E03.md) | [results/E03/report.md](results/E03/report.md) | `21c922b` | 8,800 行；141.4 m 间距下 400 m 相对 100 m 格长增加 0.2065 dB 误差 |
| `E04` | [E04.md](E04.md) | [results/E04/report.md](results/E04/report.md) | `bc0b789` | 200 行；已有本机同帧雷达时，提前共享雷达近点平均额外对准增益 0.000044 dB |
| `E05` | [E05.md](E05.md) / [E05-v1.1.md](E05-v1.1.md) | [results/E05/report.md](results/E05/report.md) | `a9d8c42` / `31aebf7` | 1,000 行；主场景直达均值 `198.8`、绕行均值 `198.6`（500 世界） |
| `E06` | [E06.md](E06.md) | [results/E06/report.md](results/E06/report.md) | `dabdbe6` | 2,000 行；绕行共享 vs 屏蔽改选 243/500、改交付 3 次；直达改选 260/500、改交付 0 次 |
| `E07` | [E07.md](E07.md) | [results/E07/report.md](results/E07/report.md) | `b3c2bbb` | 2,000 行；绕行仅导频 vs 均屏蔽改选 `246/500`，交付 `1 胜 / 497 平 / 2 负` |
| `E08` | [E08.md](E08.md) | [results/E08/report.md](results/E08/report.md) | `e30bb96` | 2,000 行；主场景绕行上行迟到岸站改选 `243/500`、下行迟到岸站改选 `0/500`，两组实飞均改变 `243/500` |

运行独立核验命令：

```bash
python scripts/verify_historical_results.py
```
