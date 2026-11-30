---
language:
  - zh
task_categories:
  - text-generation
pretty_name: zh-common-sense-sft-v1
---

# zh-common-sense-sft-v1

中文指令/对话 SFT 数据，从公开语料清洗、去重、过滤而来，用于微调
`zh-common-sense-236m-v3` 这类小模型。

## 规模

| split | 条数 |
|---|---|
| train | 68,276 |
| val | 1,393 |

## 来源

| source | 条数 | 说明 |
|---|---|---|
| cqia | 39,137 | COIG-CQIA，人工整理的中文知识问答 |
| firefly | 30,000 | firefly-train-1.1M 抽样（限流，避免任务型数据淹没对话） |
| sharegpt_gpt4 | 241 | ShareGPT 中文（过滤后剩余） |
| unknown | 291 | 合成弃答样本（“我不知道，建议查资料”） |

## 清洗规则

- 中文比例 ≥ 0.5，总长 30–6000 字符
- assistant 回复 10–4000 字符
- 去掉代码块、固定拒答模板
- 精确去重 + prompt 前缀近似去重
- 以 user 开头、assistant 结尾，1–6 轮

## 格式

每行一个 JSON 列表：`[["user", "..."], ["assistant", "..."]]`，
字段 `messages`（JSON 字符串）、`n_turns`、`source`。

## 许可

各来源分别遵循其原许可；本数据集仅做清洗与格式统一，供研究使用。
