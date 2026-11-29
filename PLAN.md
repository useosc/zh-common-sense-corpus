# PLAN — 中文常识数据集 v2（自动推进）

目标：把"常识"从 2 亿 tokens 的先行版扩到 **10 亿+ tokens** 的可复用基础数据集，
并加入"知道自己不知道"的弃答切片；发布到 HuggingFace；训练一个 ~100M 模型验证。

## 0. 与 v1 的差别

| | v1（common-sense-zh） | v2（本仓库） |
|---|---|---|
| 网页来源 | 5 个 SkyPile 分片（6.2GB） | 64 个分片（~77GB） |
| 过滤后 | 35.6 万篇 / 2.55 亿字符 | 目标 400 万篇 / 30 亿字符 |
| 数据量 | 2.0 亿 tokens | 目标 10–20 亿 tokens |
| 弃答切片 | 无 | 有（"我不知道" / 查询建议） |
| 发布 | 无 | HuggingFace parquet + 数据卡 |
| 训练 | 100M / 1.5 亿 tokens | 100M / 5–10 亿 tokens |

## 1. 数据构成（目标配比，按 tokens）

| 层 | 内容 | 目标 |
|---|---|---|
| T0 生存日常 | 时间/安全/天气/生活/健康 | 8% |
| T1 校园常识 | 课标知识点、古诗、数学、科学、地理、历史 | 15% |
| T2 成人生活 | 银行/社保/租房/汽车/医院 | 7% |
| T3 通用百科 | 常识性百科 | 10% |
| F1 过滤网页（常识向） | SkyPile 高分文档 | 55% |
| U 未知/弃答 | 专业问题的"不知道+查询建议" | 5% |

## 2. 步骤

- [ ] 下载 64 个 SkyPile 分片（~77GB），校验大小
- [ ] 用 v1 的弱监督分类器过滤（阈值 0.8），按 10 进程并行；输出 parquet
- [ ] 合成 T0-T3 + U 切片（事实库扩充、模板、弃答问答）
- [ ] 频率分层 + 去重（精确哈希；MinHash 可选）
- [ ] 打包成 HuggingFace 数据集（parquet shards + data card + license 说明）
- [ ] 上传 HuggingFace（token 只从环境变量读，不写入仓库）
- [ ] 训练 100M 模型（本地 6GB 先跑 5 亿 tokens；AutoDL 可扩到 20 亿）
- [ ] 评测：常识探针 + 弃答率（unknown 集）/ 误拒率（known 集）+ BPB
- [ ] 文档、Git 提交、定时任务推进

## 3. 关于"知道自己不知道"

文献：
- Kadavath et al., 2022, *Language Models (Mostly) Know What They Know* (arXiv:2207.05221)
- Yin et al., 2023, *Do Large Language Models Know What They Don't Know?* (arXiv:2305.18153, SelfAware)
- AbstentionBench, 2025（LLM 在不可回答问题上倾向硬答）
- Guo et al., 2017, *On Calibration of Modern Neural Networks*

v2 先做**数据层**：加入"未知问题 + 我不知道 + 查询建议"的文本切片，并建评测集。
模型结构改动（弃答头、校准、RL 奖励）优先级在后，先在数据上验证行为是否出现。

## 4. 已定决策

- 不在本地留原始 77GB：过滤完成后删除 raw 分片（保留 5 个做复现样本）。
- 上传格式：parquet（text/bucket/source/score），单文件 < 500MB。
- 数据集许可证：代码 MIT；数据沿用上游（SkyPile 社区许可），以"研究用途 + 指向上游"发布。
- AutoDL：本机无账号/API token，无法代租；提供一键 runbook，本地先跑通全流程。

## v3 计划（2026-11-30 起）

目标：修掉 v2 的两个问题——物理重复、数据源单一/太小；并把模型放大。

1. **唯一化存储**：所有文档只存一份，带 `bucket` 标签；训练时用
   `train/data_weighted.py` 按层级权重（T0 6 / T1 3 / T2 2 / T3 2 / U 4 / F2 2 / F1 1）
   采样。磁盘只增唯一数据，不再存重复副本。
2. **多源**：
   - SkyPile 110 个分片（跨 dump 抽样，约 130GB）
   - FineWeb-2 中文 4 个 parquet 分片（约 19GB）
   - 维基百科中文 6 个分片（约 2GB）
   合计原始语料约 150GB，清洗后预计 6–8GB parquet（约 30–40 亿字符）。
3. **模型**：v3 236M（d=1024, L=18, H=16, KV=4, FFN=2816），约 30000 步
   × 32768 tokens ≈ 9.8 亿 tokens；4080S-32G 上约 12 小时。
4. **发布**：唯一化数据集与 v3 模型都上传 HuggingFace。
5. **流程**：便宜 GPU（4080S）先做下载/清洗/tokenize，再在同一台机训练（避免迁移）。
