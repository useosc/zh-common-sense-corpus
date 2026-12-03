---
language:
- zh
task_categories:
- text-generation
license: other
size_categories:
- 10B<n<100B
tags:
- chinese
- pretraining
- tokenized
- common-sense
---

# 中文常识语料 v4 — tokenized bins

由 `hellorobot/zh-common-sense-corpus-clean`（71GB parquet，239 part）用
`tokenizer_v4`（vocab 32768）tokenize 而成，uint16 小端。

## 文件

| 文件 | 内容 |
|---|---|
| `train_*.bin` | 训练集分片，每片 2GB；按文件名顺序拼接即完整 train.bin |
| `val.bin` | 验证集（1% 文档，按文档哈希划分） |
| `meta.json` | tokenizer sha256、doc/token 数 |
| `tokenizer_v4.json` | 对应 tokenizer |

## 规模

- tokens_train：**28,183,728,094（28.2B）**
- tokens_val：281,510,901（0.28B）
- docs_train：46,198,859
- docs_val：463,535
- 拼接后 train.bin：56.37GB；val.bin：0.56GB

## 使用

```bash
cat train_*.bin > train.bin
# TokenDataset 读取 uint16
```

tokenizer：`tokenizer_v4.json`，sha256 见 meta.json。
