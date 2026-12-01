# RoboCerebra 冻结策略评测

入口使用 RoboCerebra 自带的 LIBERO 环境、Ideal 场景、官方初态和原生状态转移判据。两种策略每次推理接收同一条完整任务原文、当前双视角和八维本体状态。场景在初次恢复并稳定后连续步进。策略运行在 `eval` 和 `inference_mode` 下，加载 checkpoint 随附的归一化统计。

## 本地配置

| 资源 | 目录 | 固定版本 |
| --- | --- | --- |
| 模拟器源码和资源 | `benchmark/.external/RoboCerebra` | `2573426c13dfcd5e7d7831c15587b058aaa1c0c0` |
| Ideal 的 10 个场景、指令、判据和初态 | `benchmark/.external/RoboCerebraBench` | `4e386b9aa266f05b199739d7b58950252244ea21` |
| SmolVLA，RoboCerebra 微调 | `models/lerobot/smolvla_robocerebra` | `b0538da48c480803662adf724471f7a585dbbd73` |
| π₀.₅，LIBERO 微调 | `models/lerobot/pi05_libero_finetuned` | `7152f13e34c6c115d808aea0e5d08aca74eac14b`（`pi05_libero_finetuned_v044`） |
| 推理与仿真 Python 环境 | `benchmark/.external/robocerebra-runtime` | Python 3.11、LeRobot 0.4.4、robosuite 1.4.0、MuJoCo 3.3.0 |

本机运行环境通过 `shared-torch.pth` 复用已有的 PyTorch CUDA 和模拟器依赖。π₀.₅ 的 Gemma 模块使用运行环境内的 Transformers 4.53.2 和 OpenPI 兼容文件，tokenizer 使用 OpenPI 的 PaliGemma SentencePiece 模型。SmolVLA 使用本地的 SmolVLM2 配置和 tokenizer，视觉模型参数从完整策略 checkpoint 加载。两个入口均可离线推理。 [RoboCerebra 源码](https://github.com/buaa-colalab/RoboCerebra/tree/2573426c13dfcd5e7d7831c15587b058aaa1c0c0) · [评测数据](https://huggingface.co/datasets/qiukingballball/RoboCerebraBench) · [SmolVLA](https://huggingface.co/lerobot/smolvla_robocerebra) · [π₀.₅](https://huggingface.co/lerobot/pi05_libero_finetuned_v044)

## 运行

从项目根目录执行。GPU 号按当前空闲设备选择，每次运行使用新的输出目录。

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 \
  bash benchmark/robocerebra/run_frozen.sh --policy smolvla --case 1 --seed 100 \
  --output paper_result/robocerebra_case1_smolvla

CUDA_VISIBLE_DEVICES=7 MUJOCO_EGL_DEVICE_ID=7 \
  bash benchmark/robocerebra/run_frozen.sh --policy pi05 --case 1 --seed 100 \
  --output paper_result/robocerebra_case1_pi05
```

两个策略默认都执行预测动作块的前 10 步。仿真控制频率为 20 Hz。每局预算按场景的标注子任务数乘以 150 计算，前 15 步用于开爪稳定，策略执行步数单独统计。评测在完成全部目标或达到步数预算时停止。

`result.json` 记录整局成功、状态转移完成率、起始状态哈希和计时。`trajectory.npz` 保留逐步仿真状态、实际执行动作与进度，`rollout.mp4` 保留两路并排画面，`vla_calls.json` 记录每次策略调用的步号与耗时。

## RoboArchitect 场景留出评测

完整评测使用作者仓库的 `splits/scenes/robocerebra.json`。六种条件各有十个 case，每个 case 的五个偶数试次用于演化，五个奇数试次用于留出评测。官方入口在优化集上比较每轮更新，再用 300 个留出试次配对比较初始与最终控制器。 [RoboArchitect 运行说明](https://github.com/roboarchitect-ai/RoboArchitect/blob/972fcfa6bf08656e39be1f6edde600f0592fde93/README.md)

本机在 `benchmark/.external/RoboArchitect` 应用运行兼容补丁，使用 `benchmark/.external/roboarchitect-runtime` 中的独立 harness 和辅助模型环境。`run_roboarchitect.sh` 设置本地模拟器数据、SmolVLA processor 和辅助模型缓存。使用 DeepSeek 时，Claude Code 通过项目环境文件加载授权信息。评测目录的 `provenance/` 保存启动脚本、固定划分、路径和补丁。

可以从项目根目录执行已有评测目录内的 `provenance/run.sh` 续跑。启动脚本读取现有 episode 记录，全部评测完成后用 `report_roboarchitect.py` 核对两套留出试次并生成 `结果.md`。`iterations/` 与 `held_out/` 保存演化和留出评测的原始轨迹、录像及每版控制器。
