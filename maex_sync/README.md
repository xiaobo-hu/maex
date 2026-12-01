# MAEX 同步消融

以当前 MAEX 和已测的 MAEX 9B 快照为对照。每个回合串行运行初始规划、局部展开、恢复规划、视觉核验和 VLA 动作块。当某项工作在途时，调度器等待该工作结束，再接纳回执并作出下一次决策。动作块内继续采集帧，核验在完整动作块结束后发起。各个回合仍可分配到独占的仿真端口并行运行。

沿用意图树、证据与安全门控、恢复策略、动作块和程序性记忆。同步消融复用对照的 DeepSeek `deepseek-flash`、Qwen3.5-9B BF16 和逐局设种的 π₀.₅。Qwen 回包沿用同一 JSON 结构、72 字符摘要和 480 token 上限。Planner 阻塞只统计动作已就绪而等待 Planner 的时间，全部串行区间保留在轨迹中供复核。

使用常驻模型和已有的独占仿真端口运行单局。批量结果目录中的 `provenance/run_and_report.sh` 支持续跑，程序性记忆按批次从修订 0 开始，重试沿用同任务、seed 和首次派发读取的修订。

```bash
.venv/bin/python -m maex_sync.run_eval --task 2 --seed 100 --env-port 8161 \
  --experience-db /tmp/maex-sync-memory.sqlite3 --learn-procedures \
  --run-dir /tmp/maex-sync-task2
```
