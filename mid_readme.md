---
language:
  - zh
task_categories:
  - text-generation
pretty_name: zh-common-sense-mid-v1
---

# zh-common-sense-mid-v1

中文 mid-training（继续预训练）语料：高质量问答 + 百科 + 常识回放，用于在
SFT 之前把模型分布往“问答/解释”方向拉一把。

## 规模

| 项 | 值 |
|---|---|
| 文档数 | 279,972 |
| tokens | 约 1.5 亿 |
| 大小 | 262MB parquet |

## 组成

| 来源 | 条数 |
|---|---|
| COIG-CQIA 问答（渲染成“问：… 答：…”文本） | 40,000 |
| 维基百科中文条目 | 200,000 |
| v3 常识语料回放（F1/F2/T0/T1） | 40,000 |

## 用途

在 base 模型上以较低学习率（1e-4 → 1e-5，余弦退火）训练约 1 亿 tokens，
再进入 SFT；回放数据用于抑制遗忘。

每条只有 `text` 字段。
