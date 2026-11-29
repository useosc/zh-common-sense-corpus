# 中文常识数据集 v2（zh-common-sense-corpus）

面向"只懂常识、知道自己不知道"的小模型的基础数据集。定义：中国 15 岁（九年义务教育
毕业）普通人 ≥80% 应知的知识；专业/行业知识不进常识集，而是进入"弃答"切片。

## 已发布

- 数据集：https://huggingface.co/datasets/hellorobot/zh-common-sense-corpus
  （538 万行 / 约 25 亿 tokens，13 个 parquet 分片）
- 模型：https://huggingface.co/hellorobot/zh-common-sense-100m-v2
  （100.68M，786M tokens，val 3.846 / BPB 1.167）

## v2 结果摘要

| 指标 | v1（158M tokens） | v2（786M tokens） |
|---|---|---|
| BPB | 1.305 | **1.167** |
| 常识探针 85 题 | 44.7% | 34.1% |
| 弃答率（20 个专业问题） | — | 0% |

数据量提升让语言建模更好，但常识探针没有提升、弃答行为没有出现——原因是 v2 里
事实/弃答切片占比过低（约 0.2% / 0.01%）。详细分析与下一版建议见
[docs/08-results.md](docs/08-results.md)。

## 组成

| 层 | 内容 | 频率 |
|---|---|---|
| T0 生存日常 | 时间、安全、天气、生活、健康 | ×6 |
| T1 校园常识 | 课标知识点、古诗、数学、科学、地理、历史 | ×3 |
| T2 成人生活 | 银行、社保、租房、汽车、医院 | ×2 |
| T3 通用百科 | 常识性百科 | ×2 |
| F1/F2 过滤网页 | SkyPile 中常识向文档 | ×1 / ×2 |
| U 未知/弃答 | 专业问题 + "我不知道，建议查资料" | ×4 |

## 规模

- 网页来源：SkyPile-150B 64 个分片（约 77 GB）
- 过滤后：见 `data/processed/web_common_meta.json`
- 合计：见 `stats.json`

## 数据卡

见 [docs/01-data-card.md](docs/01-data-card.md)（含来源、许可、清洗规则、偏差与局限）。

## 管线

```bash
powershell -File scripts/download_shards.ps1 -Start 5 -End 63
python data/scripts/synth.py              # T0-T3 合成
python data/scripts/synth_unknown.py      # U 弃答切片
python data/scripts/filter_web_v2.py --workers 10 --delete-raw
python data/scripts/build_corpus_v2.py    # 频率分层 + 去重 + stats
```

## 关于"知道自己不知道"

数据层先做：专业问题的弃答样本 + 常识问题的正常回答，训练模型区分两者。
评测：unknown 集弃答率、known 集误拒率。文献见 `PLAN.md` 第 3 节。

## 许可

代码 MIT；数据沿用上游许可（SkyPile：Skywork 社区许可），本仓库只发布派生语料并
指向上游，不重新分发原始网页。
