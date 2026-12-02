# 实验注册表

实验阶段的原则：**数据、tokenizer、结构、训练配比任何一项变化，都必须是一条独立记录**，
不能只在聊天里说"改了"。

## 文件

- `registry.jsonl`：每行一个实验，机器可读，按 id 递增
- 每条记录的字段如下，缺一项就要写 `null` 并说明原因

```json
{
  "id": "003",
  "name": "v3-236m",
  "date": "2026-11-30",
  "stage": "pretrain",            // pretrain | mid | sft | rl
  "model": {
    "arch": "dense",
    "params": 236491776,
    "d_model": 1024, "n_layers": 18, "n_heads": 16, "n_kv_heads": 4,
    "ffn_hidden": 2816, "max_seq_len": 512, "tie_embeddings": true,
    "vocab_size": 32768
  },
  "data": {
    "name": "zh-common-sense-corpus-v3",
    "repo": "hellorobot/zh-common-sense-corpus-v3",
    "train_tokens": 983040000,
    "docs": 10938305,
    "composition": {"skypile": 9024187, "fineweb2": 1724775, "wikipedia": 299868},
    "sampling": "tier-weighted T0=6 T1=3 T2=2 T3=2 U=4 F2=2 F1=1"
  },
  "tokenizer": {"path": "tokenizer/artifacts/tokenizer.json", "sha256": "..."},
  "config": "configs/v3_236m.toml",
  "commit": "c3d45eb",
  "hardware": "AutoDL 4080S-32G",
  "duration_min": 547,
  "results": {"val_loss": 3.6115, "val_ppl": 37.02, "bpb": 1.1402,
              "mc_probe_acc": 0.4706, "abstain_rate": 0.0},
  "artifacts": {
    "hf_model": "hellorobot/zh-common-sense-236m-v3",
    "local_ckpt": "checkpoints/v3_local/best.pt"
  },
  "notes": "唯一化数据首跑；tokenizer 被覆盖过一次，评测用重训 tokenizer 后修正"
}
```

## 规则

1. **新实验 = 新 id**，哪怕只改了数据配比
2. 必须记录 `tokenizer.sha256`（bins 的 meta.json 里有）和 `commit`（代码状态）
3. `results` 里只放**同一 tokenizer、同一评测集**下的数，不同口径不能混在一行
4. 失败的实验也要记，`notes` 写明失败原因（比如 SFT loss 塌陷、context 越界）
5. 产物必须可追溯：HF 链接或本地路径至少有一个

## 自动记录

训练脚本结束时会把 `experiment.json` 写进 `checkpoints/<run>/`（字段同上，自动填模型结构、
数据 meta、tokenizer hash、git commit、最终指标）。`scripts/experiment.py` 可把它合并进
`registry.jsonl`：

```bash
python scripts/experiment.py add checkpoints/model_v3/experiment.json
```

## 验证实验的记录要求

数据/过滤类的实验，除了上面的字段，还必须记录：

- **teacher 分布**：各分数档的数量与占比
- **cost**：实际 tokens（输入/输出/缓存命中）与估算费用
- **学生指标**：AUC、固定保留率下的 precision/recall、误收/误杀数量
- **灰色地带**：0.35–0.65 概率区间样本数，是否抽样人工/LLM 复核
- **换算**：raw GB → tokens 的估算过程
- **风险与失败**：明确写出"已知偏差"，比如学生偏严、老师误判、分布偏移

对应的机器可读文件：`experiments/filter_eval.json`；可读报告：`docs/18-filter-validation.md`。
