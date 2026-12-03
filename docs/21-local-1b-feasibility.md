# 21 — 本地训练 1B 的可行性研究（2026-12-04）

环境：RTX 4050 Laptop **6.44GB**，24 核，42.6GB RAM，torch 2.13+cu126，Windows。

## 一、能不能训上

能。0.84B 模型（d1536 / L32 / H16 / KV4 / FFN4096 / vocab 32768）的显存方案：

- bf16 权重 + 激活
- 逐层 `torch.utils.checkpoint`（梯度检查点）
- `bitsandbytes.optim.AdamW8bit`（优化器状态 2×1 byte/参数）
- micro-batch 3，seq 512

| 配置 | 峰值显存 | tokens/s |
|---|---|---|
| seq512 bs1 | 6.94GB | 660 |
| seq512 bs2 | 5.24GB | 1,274 |
| **seq512 bs3** | **5.17GB** | **1,506** |
| seq512 bs4 | 7.04GB | 1,610（开始溢出共享内存） |
| fp16 bs3 | 6.91GB | 1,420 |
| vocab16k bs4 | 8.48GB | 205（溢出差） |

**结论：bf16 + seq512 + bs3 + 8bit Adam + 梯度检查点 = 1,506 tok/s，5.17GB，是最稳的点。**

## 二、Muon 对比（用户提议）

| 优化器 | 显存 | tokens/s |
|---|---|---|
| 8bit AdamW | **5.17GB** | **1,502** |
| Muon（ns=5） | 6.96GB | **74** |
| Muon（ns=3） | 8.69GB | 35 |

Muon 在 1B/6GB 上不可行：

1. **内存并不更小**：Muon 只有 1 个动量（bf16 约 2GB），但 Newton-Schulz 每步要为 200+ 个矩阵做 3–5 次 matmul，临时张量把峰值推到 6.96GB；8bit Adam 状态也是 2GB，峰值反而 5.17GB
2. **速度差 20 倍**：NS 的 Python 逐参数循环 + 小矩阵 matmul 在 4050 上极慢，还触发显存溢出
3. 我们此前的 30M 小模型实验（实验 007）里 Muon 靠样本效率赢 1.36×，但那是 10 倍小的模型、显存不紧张；1B 上 NS 开销压倒了收益

## 三、每晚上限

9 小时（22:00–07:00）= 32,400s × 1,506 tok/s ≈ **4,880 万 tokens/晚**。

| 目标 | 晚数 | 时间 |
|---|---|---|
| 1B × 3 亿 tokens（原型） | 6 晚 | 约 1 周 |
| 1B × 5B tokens | 102 晚 | 约 3.5 个月 |
| 1B × 20B tokens（Chinchilla） | 410 晚 | 约 1.1 年 |

**正式训练不可行；原型（1–5 亿 tokens）可行。**

## 四、还能优化的方向（按收益排序）

1. **融合交叉熵**（Liger/flash-attn 的 fused CE）：logits 32k 词表是显存和带宽大头
2. **16k 词表 + bs2**：理论省 30% logits 开销，但刚才 bs4 溢出，需重测 bs2
3. **torch.compile**：Windows 缺 Triton，torch 2.13 可再试 triton-windows 轮子
4. **每两层 checkpoint**：省约 20–30% 时间，代价是显存 +0.5GB
5. **CPU offload（FSDP/DeepSpeed）**：换更大 batch，但 PCIe 会成为新瓶颈
6. **Lion / Adafactor**：1 个状态、无二阶矩，显存与 8bit Adam 相当，速度接近，可做 A/B

## 五、结论与建议

- 本地训 1B 原型完全可行：1 周晚上可跑 3 亿 tokens
- 想要“能用的 1B”，必须云上 8×A100（约 33 小时、¥1,800）
- 建议本地先做 **1B × 3 亿 tokens 原型**，验证架构、loss 曲线和夜间断点续训流程
