# 32k / 64k / 128k，输出 2048（不带 nsys）

模型是 Qwen3-4B，两张 A100-40GB，张量并行为 2。输出长度固定为 2048。输入长度取 32768、65536、131072。Batch 取 1、2、4。不带 nsys。

Full attention 的 prefill 和 decode 都用 FlashInfer，不加载 ZoomKV。ZoomKV 这一组是 offload：prefill 用稠密注意力，检索内容放在 CPU，题目对应的块在 decode 开始前选一次，之后每个新 token 按这个固定下标取 KV。`final_topk` 是 100。九组 ZoomKV 的日志都有 `decode CUDA graph capture finished`，decode 阶段 `cuda graph: True`。

64k 和 128k 的上下文超过 40960，两种模式都开了 YaRN（factor 4）。32k 不开。

Full attention 的 batch 4 没有跑。三条 128k 序列的 KV 大约 27 GB，超过每卡大约 24.8 GB 的 KV 预算；32k 和 64k 的 batch 4 这次一并跳过。ZoomKV 的 batch 4 照常跑完，四条请求都完成。

原始记录在 GPU 服务器 `/root/zoomkv_e2e/decode_len32k64k128k_out2048/summary.tsv`。

## 两列速度分别是什么

- **Prefill**：客户端的平均 TTFT，单位是秒。Batch 为 1 时，这就是这一条的 prefill 时间。Batch 大于 1 时，请求逐条 prefill，平均值把前面请求还在 prefill 时的排队算进去。
- **Decode 速度**：每个请求生成一个 token 要多少毫秒，再换成 tok/s。它不把 prefill 算进去。Batch 大于 1 时，这仍是单条请求的速度，不是几条加总。
- **总吞吐**：这一批实际生成的全部分 token，除以从发请求到全部结束的墙钟时间。Prefill 算在分母里。Batch 大于 1 时，这是几条请求合在一起的吞吐。

## Batch 1 和 2：两种模式对照

| Batch | 输入 | 模式 | Prefill s | Decode 毫秒/token | Decode tok/s | 总耗时 s | 总吞吐 tok/s |
|------:|-----:|------|----------:|------------------:|-------------:|---------:|-------------:|
| 1 | 32768 | full attention | 1.42 | 7.91 | 126.47 | 17.63 | 116.17 |
| 1 | 32768 | ZoomKV offload | 4.23 | 8.12 | 123.13 | 20.88 | 98.06 |
| 1 | 65536 | full attention | 4.20 | 9.64 | 103.75 | 23.96 | 85.49 |
| 1 | 65536 | ZoomKV offload | 8.15 | 8.11 | 123.34 | 24.76 | 82.70 |
| 1 | 131072 | full attention | 14.61 | 13.06 | 76.58 | 41.36 | 49.52 |
| 1 | 131072 | ZoomKV offload | 20.81 | 8.20 | 122.01 | 37.61 | 54.45 |
| 2 | 32768 | full attention | 2.13 | 10.08 | 99.17 | 22.79 | 179.72 |
| 2 | 32768 | ZoomKV offload | 6.10 | 9.31 | 107.43 | 25.17 | 162.71 |
| 2 | 65536 | full attention | 6.30 | 14.11 | 70.86 | 35.21 | 116.32 |
| 2 | 65536 | ZoomKV offload | 14.04 | 9.35 | 106.98 | 33.20 | 123.38 |
| 2 | 131072 | full attention | 21.97 | 23.38 | 42.78 | 69.86 | 58.63 |
| 2 | 131072 | ZoomKV offload | 39.93 | 9.41 | 106.23 | 59.23 | 69.16 |

Batch 大于 1 时，上表的 Prefill 是两条请求 TTFT 的平均。较慢那条（p99）分别是：

| Batch | 输入 | Full attention p99 s | ZoomKV p99 s |
|------:|-----:|---------------------:|-------------:|
| 2 | 32768 | 2.77 | 6.88 |
| 2 | 65536 | 8.31 | 14.93 |
| 2 | 131072 | 29.13 | 40.99 |

## Batch 4：只跑了 ZoomKV offload

| 输入 | Prefill 平均 s | Prefill p99 s | Decode 毫秒/token | Decode tok/s | 总耗时 s | 总吞吐 tok/s |
|-----:|---------------:|--------------:|------------------:|-------------:|---------:|-------------:|
| 32768 | 9.89 | 12.07 | 10.94 | 91.42 | 32.30 | 253.60 |
| 65536 | 22.88 | 27.99 | 12.40 | 80.67 | 48.29 | 169.65 |
| 131072 | 65.97 | 79.61 | 16.66 | 60.03 | 100.11 | 81.83 |

## 可以直接讲的结论

Decode 上，ZoomKV 在 batch 1 和 batch 2 几乎不随输入变长。Batch 1 从 32k 到 128k 都在 8.11–8.20 ms/token，大约 122–123 tok/s。Batch 2 在 9.31–9.41 ms/token，大约 106–107 tok/s。Full attention 随长度上升：batch 1 从 7.91 ms 到 13.06 ms（126.47 降到 76.58 tok/s），batch 2 从 10.08 ms 到 23.38 ms（99.17 降到 42.78 tok/s）。

和 full attention 比，32k、batch 1 时 full attention 的 decode 略快（126.47 对 123.13 tok/s）。从 64k 开始 ZoomKV 更快。128k、batch 2 时，ZoomKV 是 106.23 tok/s，full attention 是 42.78 tok/s，大约 2.5 倍。

Prefill 上，每一格都是 ZoomKV 更慢。Batch 1 的 TTFT 分别是 4.23 对 1.42 秒、8.15 对 4.20 秒、20.81 对 14.61 秒。绝对差距大约是 2.8 秒、4.0 秒、6.2 秒。

整次请求的总吞吐要把这段 prefill 算进去。32k 时 full attention 更高（batch 1 是 116.17 对 98.06 tok/s，batch 2 是 179.72 对 162.71 tok/s）。128k 时 ZoomKV 更高（batch 1 是 54.45 对 49.52 tok/s，batch 2 是 69.16 对 58.63 tok/s），墙钟也更短（37.61 对 41.36 秒，59.23 对 69.86 秒）。

Batch 4 只有 ZoomKV。Decode 从 32k 的 10.94 ms/token 升到 128k 的 16.66 ms/token（91.42 降到 60.03 tok/s）。总吞吐从 253.60 tok/s 降到 81.83 tok/s，128k 的 prefill 平均已经到 65.97 秒。
