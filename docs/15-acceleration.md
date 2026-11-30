# 15 — 加速训练实验（本地）

两个小实验：Muon vs AdamW、torch.compile。都在本地 RTX 4050 6GB 上完成。

## 1. Muon vs AdamW（可复现）

设置：30M 代理模型（d=512 / 8 层 / 8 头 / FFN 1408），本地 SFT 文本切出的 bin，
seq 256、batch 8、1200 步（约 307 万 tokens），同种子、同学习率调度
（AdamW 3e-4，Muon 3e-3 + AdamW 3e-4 给 1D 参数），余弦退火。

| 优化器 | 最后 val loss（1200 步） | 相对 |
|---|---|---|
| AdamW | **7.143** | — |
| Muon | **6.780** | -0.36 nats（困惑度约为 AdamW 的 1/1.43） |

结论：

- Muon 在相同 token 数下**确实更好**，但幅度是 ~5% loss，不是论文里的 2× 样本效率
- 这个 LR 没有专门调过，30M/3M tokens 也太小，只能算“方向性证据”
- 下一步值得在 236M、1–2 亿 tokens 上复核

复现：`python demo/muon_study.py`（结果写 `experiments/muon_vs_adamw.json`）

## 2. torch.compile

| 项 | 结果 |
|---|---|
| 236M eager 训练步 | 9.9–10.3 steps/s（bs1 × seq256 ≈ 2.5k tok/s） |
| torch.compile | **本地不可用**：Windows 版 PyTorch 没带 Triton；装了 `triton-windows` 后又被 gcc/CUDA Toolkit 路径问题卡住 |

结论：Windows 上不要指望 torch.compile；Linux 云机上 Triton 正常，预计 10–30% 提升，
下次租机器时顺手测。

## 3. 对 1B 计划的意义

- Muon 若在 236M 上复现，等效于省 5–10% 算力，不改变“1B 在 ¥75 预算内不可行”的结论
- 真正的加速来自多卡（FSDP）和更大 batch，而不是单卡技巧
