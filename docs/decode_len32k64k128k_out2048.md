# 16k / 32k / 64k / 128k，输出 2048（不带 nsys）

模型是 Qwen3-4B，两张 A100-40GB，张量并行为 2。输出长度固定为 2048。输入长度取 16384、32768、65536、131072。Batch 取 1 和 2。不带 nsys。启动参数里没有 `--disable-custom-all-reduce`，custom all-reduce 开着。

Full attention 的 prefill 和 decode 都用 FlashInfer，不加载 ZoomKV。ZoomKV 这一组是 offload：prefill 用稠密注意力，检索内容放在 CPU。每个 decode token 在 CUDA graph 里按当前 query 重新算 topk，再按这个下标取 KV。`final_topk` 是 100。

16k 和 32k 加上 2048 的输出仍不超过 40960，不开 YaRN。64k 和 128k 的上下文超过 40960，两种模式都开了 YaRN（factor 4）。

这次没有跑 batch 4。

原始记录在 GPU 服务器 `/root/zoomkv_e2e/decode_b1b2_l16to128k_o2048/summary.tsv`。

## 两列速度分别是什么

- **Prefill**：客户端的平均 TTFT，单位是秒。Batch 为 1 时，这就是这一条的 prefill 时间。Batch 大于 1 时，请求逐条 prefill，平均值把前面请求还在 prefill 时的排队算进去。
- **Decode 速度**：每个请求生成一个 token 要多少毫秒，再换成 tok/s。它不把 prefill 算进去。Batch 大于 1 时，这仍是单条请求的速度，不是几条加总。
- **总吞吐**：这一批实际生成的全部分 token，除以从发请求到全部结束的墙钟时间。Prefill 算在分母里。Batch 大于 1 时，这是几条请求合在一起的吞吐。

## Batch 1 和 2：两种模式对照

| Batch | 输入 | 模式 | Prefill s | Decode 毫秒/token | Decode tok/s | 总耗时 s | 总吞吐 tok/s |
|------:|-----:|------|----------:|------------------:|-------------:|---------:|-------------:|
| 1 | 16384 | full attention | 0.59 | 6.306 | 158.58 | 13.52 | 151.49 |
| 1 | 16384 | ZoomKV offload | 1.82 | 9.530 | 104.93 | 21.35 | 95.93 |
| 1 | 32768 | full attention | 1.42 | 7.173 | 139.41 | 16.12 | 127.05 |
| 1 | 32768 | ZoomKV offload | 3.26 | 9.694 | 103.16 | 23.13 | 88.55 |
| 1 | 65536 | full attention | 4.22 | 8.879 | 112.62 | 22.42 | 91.36 |
| 1 | 65536 | ZoomKV offload | 7.16 | 10.301 | 97.08 | 28.27 | 72.45 |
| 1 | 131072 | full attention | 14.62 | 12.295 | 81.33 | 39.82 | 51.44 |
| 1 | 131072 | ZoomKV offload | 20.08 | 11.415 | 87.61 | 43.47 | 47.11 |
| 2 | 16384 | full attention | 0.85 | 7.375 | 135.59 | 15.97 | 256.47 |
| 2 | 16384 | ZoomKV offload | 2.71 | 10.320 | 96.90 | 23.86 | 171.70 |
| 2 | 32768 | full attention | 2.11 | 9.257 | 108.02 | 21.08 | 194.29 |
| 2 | 32768 | ZoomKV offload | 5.52 | 10.760 | 92.94 | 27.57 | 148.58 |
| 2 | 65536 | full attention | 6.33 | 13.296 | 75.21 | 33.58 | 121.97 |
| 2 | 65536 | ZoomKV offload | 13.52 | 11.908 | 83.98 | 37.93 | 108.00 |
| 2 | 131072 | full attention | 21.97 | 22.539 | 44.37 | 68.14 | 60.11 |
| 2 | 131072 | ZoomKV offload | 39.37 | 14.019 | 71.33 | 68.09 | 60.15 |

Batch 大于 1 时，上表的 Prefill 是两条请求 TTFT 的平均。较慢那条（p99）分别是：

| Batch | 输入 | Full attention p99 s | ZoomKV p99 s |
|------:|-----:|---------------------:|-------------:|
| 2 | 16384 | 1.08 | 3.09 |
| 2 | 32768 | 2.76 | 5.93 |
| 2 | 65536 | 8.34 | 14.03 |
| 2 | 131072 | 29.12 | 40.05 |

## 可以直接讲的结论

Decode 上，ZoomKV 会随输入变长变慢。Batch 1 从 16k 的 9.530 ms/token（104.93 tok/s）到 128k 的 11.415 ms/token（87.61 tok/s）。Batch 2 从 10.320 ms/token（96.90 tok/s）到 14.019 ms/token（71.33 tok/s）。Full attention 掉得更快：batch 1 从 6.306 ms 到 12.295 ms（158.58 降到 81.33 tok/s），batch 2 从 7.375 ms 到 22.539 ms（135.59 降到 44.37 tok/s）。

和 full attention 比，16k、32k，以及 64k 的 batch 1，都是 full attention 的单条 decode 更快。ZoomKV 从 64k 的 batch 2 开始更快：83.98 对 75.21 tok/s。128k 时 batch 1 是 87.61 对 81.33 tok/s，batch 2 是 71.33 对 44.37 tok/s，大约 1.6 倍。

Prefill 上，每一格都是 ZoomKV 更慢。Batch 1 的 TTFT 分别是 1.82 对 0.59 秒、3.26 对 1.42 秒、7.16 对 4.22 秒、20.08 对 14.62 秒。

整次请求的总吞吐要把这段 prefill 算进去。16k、32k、64k 都是 full attention 更高。128k 的 batch 1 仍是 full attention 略高（51.44 对 47.11 tok/s）。128k 的 batch 2 两边几乎一样（60.15 对 60.11 tok/s），墙钟分别是 68.09 秒和 68.14 秒。
