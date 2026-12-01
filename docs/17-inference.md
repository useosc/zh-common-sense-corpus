# 17 — 推理为什么慢，量化和加速实测

## 1. Profiler：每 token 737 个 kernel

236M SFT 模型，单序列生成 20 个 token 的 CUDA profiler：

| 项 | 数值 |
|---|---|
| CUDA kernel 数 | **14,740 / 20 tokens = 737 / token** |
| CUDA 总时间 | 271ms（13.6ms/token） |
| GEMV kernel | 约 120 次/token，占 8.4ms |
| `torch.cat`（KV cache 拼接） | 38 次/token |
| elementwise kernel | 2,217 次 / 20 tokens |

关键：单个 1024×2816 的 GEMV 只要 **0.024ms**，但每 token 有 120 个 GEMV + 几百个
小 kernel。**瓶颈是 kernel 启动/调度，不是矩阵乘法。**

理论下限：236M fp32 = 0.95GB，每个 token 必须读一遍，4050 显存带宽约 192GB/s
→ **5ms/token（约 200 tok/s）**；实测 13.6ms，说明还有 2.7× 的调度开销。

## 2. 量化实测（bitsandbytes）

注意：笔记本 GPU 空闲时降频到 210MHz，必须先跑 100 token 预热再测，否则数字会
差 8 倍（第一次测出 8.7 tok/s 就是没预热）。

| 精度 | 速度 | 相对 fp32 |
|---|---|---|
| fp32 | **74.3 tok/s** | 1.0× |
| NF4（4-bit） | 24.3 tok/s | **0.33×** |
| int8（LLM.int8） | 14.3 tok/s | **0.19×** |

**结论：量化在这台机器上不会加速单序列推理，反而更慢。**

原因：
- bnb 的 4/8bit 线性层是"反量化 + GEMM"，多了一层 kernel
- batch=1 的 GEMV 本来就喂不满 GPU，反量化的固定开销占比更大
- 量化真正省的是**显存**（4-bit 权重约 0.12GB），可以让你把 1B 模型塞进 24GB 卡或开更大 batch

## 3. 什么才会真的加速

| 方法 | 预期 | 状态 |
|---|---|---|
| **CUDA Graphs**（把每 token 的一串 kernel 捕获成图） | 2–4× | 需要静态 KV cache + mask，工作量中等 |
| **批量推理**（多用户） | 吞吐线性增长，延迟不变 | 本机 bs=4 已到 268 tok/s |
| **投机解码**（小 draft 模型） | 1.5–2.5× | 需要额外小模型 |
| 融合算子（llama.cpp/ORT） | 2–3× | 要改写模型或导出 |
| 量化 | 省显存，不省时间 | 已实测 |
| torch.compile | Linux 上 10–30% | Windows 不可用 |

## 4. 下一步建议

1. 先在 Linux 云机上试 **CUDA Graph**（`torch.cuda.CUDAGraph` + 预分配 512 长度
   KV cache + attention mask），这是单序列延迟最直接的解法
2. Web 端做**并发批处理**：多人同时提问时合并成一个 batch，总吞吐已实测 4×
3. 量化留给"要在 6GB 上跑 1B"的场景，不作为加速手段

## 附：基准脚本

- `demo/bench_profile.py`：kernel 数与时耗
- `demo/bench_quant.py`：fp32 / NF4 / int8 对比（带预热）
- `demo/bench_speed.py`：dtype 与 batch 对比
