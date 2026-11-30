# 13 — 结果总览（v1 → v3 → SFT）

## 指标

| 实验 | 模型 | 训练 tokens | v3 验证集 BPB | 常识探针 | 弃答率 | 误拒率 |
|---|---|---|---|---|---|---|
| 001 v1-common | 100.68M | 1.58 亿 | —（v1 口径 1.305） | 44.7% | — | — |
| 002 v2 | 100.68M | 7.86 亿 | —（v2 口径 1.167） | 34.1% | 0% | 0% |
| 003 v3 | 236.49M | 9.83 亿 | **1.140** | **47.1%** | 0% | 0% |
| 004 v3-mid（失败） | 236.49M | +0.98 亿 | 1.741 | 30.6% | 0% | 0% |
| 005 v3-sft | 236.49M | +1.5 万条 SFT | — | 38.8% | **15%** | 10% |

说明：

- v1/v2 的 BPB 是在各自验证集上算的，不能与 v3 的 1.140 直接比
- v3 的探针 47.1% 是目前最好；SFT 后降到 38.8%，属于 SFT 分布漂移，但幅度偏大
- 弃答率在 SFT 后第一次不为 0（15%），代价是 10% 误拒

## 已发布

| 产物 | 链接 |
|---|---|
| 唯一化预训练数据 | https://huggingface.co/datasets/hellorobot/zh-common-sense-corpus-v3 |
| SFT 数据 | https://huggingface.co/datasets/hellorobot/zh-common-sense-sft-v1 |
| mid 数据 | https://huggingface.co/datasets/hellorobot/zh-common-sense-mid-v1 |
| 评测日志 | https://huggingface.co/datasets/hellorobot/zh-common-sense-logs |
| v3 基座 | https://huggingface.co/hellorobot/zh-common-sense-236m-v3 |
| mid 检查点 | https://huggingface.co/hellorobot/zh-common-sense-236m-v3-mid |
| SFT 模型 | https://huggingface.co/hellorobot/zh-common-sense-236m-v3-sft |

## 结论

1. **数据规模有效**：73GB/1 源 → 186.7GB/3 源，BPB 1.167 → 1.140，探针 34.1% → 47.1%
2. **物理重复没必要**：唯一化存储 + 层级加权采样，同样能训出更好的模型，还省空间
3. **mid 不是默认路线**：lr 1e-4 + 回放 14% 直接灾难性遗忘（BPB 1.14→1.74），
   下一版必须 lr ≤2e-5、回放 ≥70%
4. **SFT 能学会格式，但事实性受限于 236M 与数据配比**；弃答行为可以通过数据诱导出来
5. **下一步优先级**：SFT 数据重配比（去任务型、加事实）+ 10–20% 预训练 rehearsal +
   弃答校准，而不是继续堆参数

## 复现

```bash
# 预训练
python train/train_weighted.py --config configs/v3_236m.toml
# mid（失败配置，仅作对照）
python train/train.py --config configs/v3_mid.toml
# SFT
python sft/train_sft.py --ckpt checkpoints/model_v3/best.pt --epochs 2 --bs 8 --accum 4 --lr 2e-5
# 评测
python eval/mc_probe.py --ckpt <ckpt> --tag <tag>
python eval/abstention.py --ckpt <ckpt> --tag <tag>
```
