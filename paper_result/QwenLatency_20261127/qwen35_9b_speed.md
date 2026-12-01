# Qwen3.5-9B 视觉核验延迟实测

**四卡 TP4 的常规解码最快。** 四图回放平均 **1.19 秒**，比单卡减少 **57.6%**。最快一条完整回包为 **1.02 秒**（Task 23 请求 1）。使用 MAEX 原始图像窗口和原请求 schema 时，平均 **1.51 秒**，最快完整回包 **1.07 秒**（Task 08 请求 7）。

| 配置 | GPU | 平均 (s) | P50 (s) | P90 (s) | 平均首 token (s) | 输出 token | 覆盖全部目标 | 最短完整回包 (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单卡 | 0 | 2.80 | 2.52 | 3.78 | 0.31 | 100.8 | 9/12 | 2.28 |
| 单卡 + MTP-2 | 2 | 2.03 | 1.94 | 2.50 | 0.33 | 100.5 | 9/12 | 1.74 |
| 双卡 TP2 | 6、7 | 1.70 | 1.67 | 2.00 | 0.28 | 106.3 | 10/12 | 1.43 |
| 四卡 TP4 | 0、2、6、7 | 1.19 | 1.19 | 1.42 | 0.33 | 100.1 | 9/12 | 1.02 |
| 四卡 TP4 + MTP-1 | 0、2、6、7 | 1.40 | 1.38 | 1.67 | 0.34 | 101.4 | 9/12 | 1.21 |
| 四卡 TP4，原始图像窗口 | 0、2、6、7 | 1.51 | 1.47 | 1.88 | 0.42 | 127.2 | 11/12 | 1.07 |

使用官方 `Qwen/Qwen3.5-9B` BF16 权重、vLLM 0.24.0 和 NVIDIA RTX A6000。所有模型回包使用具名 JSON，包含判断、证据类型、原始帧名与自然语言摘要，温度为 0。每种配置预热一次，并对相同的 12 个 RoboMemArena 核验窗口串行计时。五种四图配置的消息哈希与输入 token 逐条相同。原始窗口含 **4–10 张图**，平均 **8.4 张**。CSV 收录 84 条正式回包。

- 正式样本全部是单请求且服务端排队时长小于 10 毫秒。返回耗时计到流结束。目标覆盖按请求中的步骤 ID 校验，覆盖不足的回包计入平均与分位数，最短值只统计覆盖全部目标的回包。
- 五种四图配置共同完整覆盖的 **9 个窗口**上，单卡、双卡、四卡常规解码分别为 **3.00、1.74、1.23 秒**。单卡到四卡的单位 token 解码耗时从 **24.68 降到 8.58 毫秒**。
- MTP-1 和 MTP-2 分别使用一个和两个 draft token。默认 CUDA Graph 模式下，单卡 MTP-2 的 Triton 内核在捕获时初始化失败。MTP 的实测使用 PIECEWISE 捕获。并发启动时的显存探测冲突通过每 rank 固定 512 MiB KV 缓存解决。 [vLLM MTP 说明](https://docs.vllm.ai/en/stable/features/speculative_decoding/)
- 单卡与双卡两个副本用三张 GPU 并行处理同一批窗口。12 个请求共 **13.79 秒**，吞吐 **0.87 请求/秒**，目标完整覆盖 **10/12**。

## 当前服务

Base URL 为 `http://127.0.0.1:8275/v1`，模型名为 `Qwen/Qwen3.5-9B`。服务在 GPU 0、2、6、7 上以 TP4 运行。复现命令从仓库根目录执行。

```bash
CUDA_VISIBLE_DEVICES=0,2,6,7 VLLM_USE_FLASHINFER_SAMPLER=0 \
  models/.venv-observer/bin/vllm serve models/Qwen3.5-9B \
  --served-model-name Qwen/Qwen3.5-9B --host 127.0.0.1 --port 8275 \
  --dtype bfloat16 --tensor-parallel-size 4 --mm-encoder-tp-mode data \
  --gpu-memory-utilization 0.18 --kv-cache-memory-bytes 536870912 \
  --performance-mode interactivity --max-num-seqs 1 --max-model-len 4096 \
  --max-num-batched-tokens 4096 --limit-mm-per-prompt '{"image":12,"video":0}' \
  --mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":65536}}' \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}'
```

[逐请求回包、队列与耗时](qwen35_9b_speed.csv)
