---
license: other
license_name: skywork-community-license
language:
  - zh
size_categories:
  - 1B<n<10B
task_categories:
  - text-generation
pretty_name: zh-common-sense-corpus v3 (unique)
---

# zh-common-sense-corpus v3（唯一化版）

中文常识/通用语料，每篇文档只出现一次，带层级标签；训练时按层级权重采样，
不再做物理复制。

## 规模

| 项 | 值 |
|---|---|
| 原始语料 | 186.7GB（120 个文件，3 个来源） |
| 清洗后 | 21GB parquet（120 个 part） |
| **唯一化后** | **1,094 万训练 + 11 万验证篇** |
| 字符数 | **81 亿（约 50 亿 tokens）** |

## 来源

| source | 篇数 |
|---|---|
| SkyPile | 9,024,187 |
| FineWeb-2 (cmn_Hani) | 1,724,775 |
| Wikipedia (zh) | 299,868 |
| 合成常识 T0–T3 | 约 1.2 万 |
| 合成弃答 U | 约 1.2 万 |

## 标签

- `bucket`: T0 生存日常 / T1 义务教育 / T2 成人生活 / T3 通用百科 / U 弃答未知 / F1 常识向网页 / F2 日常向网页
- `source`: skypile / fineweb2 / wikipedia / synth / synth_unknown

训练采样权重（参考）：T0 6、T1 3、T2 2、T3 2、U 4、F2 2、F1 1。

## 使用

```python
import pyarrow.parquet as pq
pf = pq.ParquetFile("train-00000.parquet")
print(pf.read_row_group(0).to_pydict()["text"][:3])
```

## 许可

SkyPile 派生语料，遵循 Skywork 社区许可；FineWeb-2 遵循 ODC-By；维基百科遵循
CC BY-SA。仅用于研究，不重新分发原始网页。
