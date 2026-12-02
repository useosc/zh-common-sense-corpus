---
language:
- zh
task_categories:
- text-generation
license: other
size_categories:
- 1B<n<10B
tags:
- chinese
- pretraining
- common-sense
- filtered
---

# 中文常识语料（过滤版，分批上传）

用 char n-gram 学生（Ridge 回归，80k 标注训练）对 SkyPile / FineWeb-2 / 中文维基
打分后，保留 `ridge >= 1.5` 的文档。分波产出，持续更新。

## 字段

| 字段 | 说明 |
|---|---|
| `text` | 文档正文（最多 4000 字符，评分只看前 600） |
| `source` | `skypile` / `fineweb2` / `wikipedia` |
| `ridge` | 学生回归预测的质量分（0–4） |
| `p_core` | 二分类学生给出的 core 概率（早期批次为 0，可忽略） |

## 分层建议

| 层 | 条件 | 用途 |
|---|---|---|
| core | ridge ≥ 2.0 | 主训练集 |
| supplement | 1.5 ≤ ridge < 2.0 | 低权重混入 |
| drop | ridge < 1.5 | 未保留 |

## 质量参考（80k 标注验证集）

- AUC(core≥3) 0.843，AUC(≥2) 0.906，Spearman 0.749
- 盲审 500 条：ridge≥2.0 时 92.7% 是有效内容（垃圾漏入 7.3%）

## 版权

原始文本版权归 SkyPile / FineWeb-2 / 维基百科来源所有，使用前请核对各自许可。
"""
