---
license: other
license_name: skywork-community-license
language:
  - zh
size_categories:
  - 1B<n<10B
task_categories:
  - text-generation
pretty_name: zh-common-sense-corpus v2
---

# zh-common-sense-corpus v2

中文常识数据集（v2）：面向"只懂常识、知道自己不知道"的小模型。

## 定义

常识 = 中国 15 岁（九年义务教育毕业）普通人 ≥80% 应会知道的知识。专业/行业知识
不进入常识集，而是进入"弃答"切片。

## 组成

| 层 | 内容 | 重复 |
|---|---|---|
| T0 | 生存/日常（时间、安全、天气、生活、健康） | ×6 |
| T1 | 义务教育知识（课标、古诗、数学、科学、地理、历史） | ×3 |
| T2 | 成人生活（银行、社保、租房、汽车、医院） | ×2 |
| T3 | 通用百科 | ×2 |
| F1/F2 | SkyPile 过滤网页（常识向 / 日常向） | ×1 / ×2 |
| U | 未知/弃答（专业问题 + "我不知道，建议查资料"） | ×4 |

## 规模

- 原始网页：61 个 SkyPile 分片（约 73GB），扫描 2,490 万篇
- 过滤保留：503.9 万篇（20.2%），36.7 亿字符
- 合成与弃答：约 1.3 万条
- 最终：503 万条唯一文档 → 538 万条（含频率重复），**约 25 亿 tokens**

## 文件

- `train-00000.parquet` … ：训练集，列 `text, bucket, source`
- `val-00000.parquet`：验证集
- `stats.json`：统计
- `01-data-card.md`：数据卡（来源、许可、偏差）

## 许可

数据为 SkyPile（Skywork 社区许可）的派生语料，仅供研究；不重新分发原始网页。
代码 MIT。

## 引用

如使用请引用本仓库；"知道自己不知道"设计参考：
- Kadavath et al., 2022, arXiv:2207.05221
- Yin et al., 2023, arXiv:2305.18153
- AbstentionBench, 2025, arXiv:2506.09038
