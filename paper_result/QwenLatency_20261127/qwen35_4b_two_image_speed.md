# Qwen3.5-4B 两图视觉核验延迟

**最快实测为八卡 TP8。** 同一批 12 个窗口采用常规具名 JSON，平均 **0.848 秒**，P90 **1.125 秒**，最短完整回包 **0.565 秒**（Task 08 请求 7）。平均首 token 为 **0.228 秒**。

| 配置 | GPU | 平均 (s) | P50 (s) | P90 (s) | 最短 (s) | 首 token (s) | 输出 token | 全目标覆盖 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单卡 | 7 | 1.922 | 2.101 | 2.667 | 1.126 | 0.229 | 120.6 | 12/12 |
| 单卡 + MTP-2 | 2 | 1.470 | 1.549 | 1.896 | 0.943 | 0.254 | 123.1 | 12/12 |
| 双卡 TP2 | 6、7 | 1.295 | 1.357 | 1.695 | 0.805 | 0.229 | 125.5 | 12/12 |
| 双卡 TP2 + MTP-2 | 0、2 | 1.366 | 1.398 | 1.816 | 0.998 | 0.258 | 120.7 | 12/12 |
| 四卡 TP4 | 0、2、6、7 | 1.047 | 1.090 | 1.471 | 0.679 | 0.254 | 122.8 | 12/12 |
| 八卡 TP8 | 0、1、2、3、4、5、6、7 | 0.864 | 0.914 | 1.096 | 0.588 | 0.252 | 119.0 | 12/12 |
| 八卡 TP8，常规证据 | 0、1、2、3、4、5、6、7 | 0.848 | 0.914 | 1.125 | 0.565 | 0.228 | 120.5 | 12/12 |

每个窗口输入最新前视和腕视两张 256×256 图像、原任务提示和实测夹爪反馈。使用 Qwen3.5-4B 官方 BF16 权重、vLLM 0.24.0、RTX A6000 和温度 0。所有请求沿用具名 JSON 与原始帧名，XGrammar 约束输出回齐本次请求的目标步骤。除标为常规证据的行以外，语法还规定每种证据类型最多输出一次，同类证据可引用输入中的两张图。各组预热一次，计时到流结束，包含新语法首次出现时的服务端开销。配对的消息哈希与历史两图请求相同。 [官方模型卡](https://huggingface.co/Qwen/Qwen3.5-4B)

## 对照

- 在证据去重这一共同条件下，4B 单卡到八卡的平均回包由 **1.922 降至 0.864 秒**。4B 八卡常规证据和去重的均值相差 **15.4 毫秒**。这批常规证据回包中有 **1 条判断**重复输出同类证据。
- 上轮 9B 四卡证据去重为 **1.235 秒**、平均 **105.9 token**。本轮 4B 四卡与八卡分别为 **1.047 和 0.864 秒**。4B 八卡去重与 9B 四卡去重的模型判定一致 **11/19**，Evidence Gate 三值结果一致 **7/19**。4B 八卡常规证据对应门控一致 **7/19**。门控一致性按回放窗口计算，实际任务成绩由闭环评测验证。
- 两个 MTP-2 配置使用分段 CUDA Graph。双卡常规与双卡 MTP 使用不同卡对。表内耗时比较的是完整部署配置。 [vLLM MTP 说明](https://docs.vllm.ai/en/stable/features/speculative_decoding/)

## 当前服务

Base URL 为 `http://127.0.0.1:8286/v1`，模型名为 `Qwen/Qwen3.5-4B`。实例使用八张卡，配置支持每个请求最多两张图。以下命令从仓库根目录执行。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 VLLM_USE_FLASHINFER_SAMPLER=0 \
  models/.venv-observer/bin/vllm serve models/Qwen3.5-4B \
  --served-model-name Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8286 \
  --dtype bfloat16 --tensor-parallel-size 8 --mm-encoder-tp-mode data \
  --gpu-memory-utilization 0.085 --kv-cache-memory-bytes 536870912 \
  --performance-mode interactivity --max-num-seqs 1 --max-model-len 4096 \
  --max-num-batched-tokens 4096 --limit-mm-per-prompt '{"image":2,"video":0}' \
  --mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":65536}}' \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}'
```

[逐请求计时和回包](qwen35_4b_two_image_speed.csv)
