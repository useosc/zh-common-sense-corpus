# PROGRESS — 中文常识数据集 v2

## 2026-11-29 18:30 | P0 | 立项
- 目标：≥10 亿 tokens 的可复用常识数据集 + "知道自己不知道"弃答切片；之后只训一个小模型。
- 本地条件：D 盘 ~250GB；HF 下载走 hf-mirror；huggingface.co 本机不可达。
- 用户要求：不要在本地下载大数据（公司电脑），尽量全部在 AutoDL 上跑。

## 2026-11-29 19:00 | P1 | 下载（本地，已停止）
- 61 个 SkyPile 分片（73.2GB）已下载；用户提出云端要求后**停止下载**，
  原始分片在过滤时已全部删除（本机不再保留 73GB）。
- 教训：SkyPile 的 437 个文件按 crawl dump 分目录，不能用连续编号拼路径；
  已改为显式 filelist + 并行下载（`scripts/download_parallel.py`）。

## 2026-11-29 21:05 | P1 | 过滤完成（本地）
- 61 分片、2,490 万篇 → 保留 503.9 万篇（20.2%）、36.7 亿字符。
- 产物 `data/processed/web_common.parquet` 5.9GB；原始分片已删。

## 2026-11-29 21:10 | P1 | 组料 + tokenizer（本地）
- 合成 T0-T3 + 弃答 U（30 主题 × 10 问法 × 5 说法，1.2 万条）。
- 组料：503 万唯一文档 → 538 万行（频率重复后），**约 25 亿 tokens**，
  13 个 parquet 分片（4.97GB）。
- 32k 中文 BPE 已训练（v2 样本 1 亿字符）。

## 2026-11-29 21:15 | P2 | 云端方案（待执行）
- 调研：AutoDL 学术加速 `source /etc/network_turbo` 可访问 huggingface.co 与
  github.com，因此云端可下载 SkyPile、可上传 HF；官方开放 API 需开发者 Token
  （控制台 → 设置），需实名账号。
- 本机无法代注册/代付，需要用户提供 AutoDL 开发者 Token 或实例 SSH。
- 已备 `scripts/cloud_run.sh`、`docs/03-autodl.md`（机器规格、磁盘、成本）。

## NEXT
1. 用户提供 AutoDL 访问方式后：创建实例（4090/3090，数据盘 100GB）→ 跑 cloud_run.sh。
2. 云端重下 61 分片 → 过滤 → 组料 → 训练 100M → 评测 → 上传 HF。
3. 或者用户自己跑一条命令，我根据日志推进。

## 2026-11-29 21:25 | P1 | 数据 QC
- 抽样 30 万行：F1 16.5 万、F2 12.0 万、U 1.19 万、T0-T3 约 2.6 千。
- 长度 p10/p50/p90 = 61/504/1137 字符；CJK 占比均值 0.844。
- 发现并修复 train/val 泄漏：原先按"重复后行号"切分，导致 T0/T1/U 的重复副本
  同时进入 train 与 val（抽样重叠 1.14%）。改为按唯一文档哈希切分后重叠为 0。
- QC 报告：docs/04-qc.md。

## 2026-11-29 21:35 | P2 | 本地回退：tokenize + 训练
- 打包 v2：2.43B train tokens + 24.5M val（uint16，4.9GB）。
- 修复 numpy int32 溢出（token 数 > 2^31）：随机采样改用 dtype=int64。
- 100M 训练启动：96 步/分钟 ≈ 12.9k tokens/s，18k 步 ≈ 6.3 小时。
- AutoDL 仍无入口（无法代注册/付费）；本地先跑满足目标的 fallback 条款。
- HuggingFace 本机不可达，上传留到云端或网络恢复后。

## 2026-11-29 23:50 | P2 | 云端训练启动（AutoDL 4090-48G）
- 用户提供 AutoDL Token 后，用官方 API 创建实例 pro-795908c338ac（4090-48G，127GB 盘）。
- 云端速度：下载 hf-mirror 2.5MB/s、HF 直连 1.2MB/s；本地→云端 SFTP 1.1MB/s。
- 决策：不重下 73GB，改为把已清洗的 5.37GB parquet 上传（75 分钟），云端只做
  tokenize（4.6GB bin）+ 训练（94k tokens/s）。
- 训练：configs/v2_100m_cloud.toml（bs 32 × accum 4 = 65,536 tokens/step，12k 步
  ≈ 7.9 亿 tokens），预计 2.3 小时；随后自动评测并上传 HF
  （hellorobot/zh-common-sense-corpus）。
- 本地训练已停止（用户在云端跑）。

## 2026-11-30 04:55 | P3 | 云端训练与发布完成
- AutoDL 4090-48G：786M tokens，43k tokens/s，约 5 小时；val 3.846 / BPB 1.167。
- 探针 34.1%（v1 44.7%），弃答率 0%，误拒率 0%。
- 数据集已发布：huggingface.co/datasets/hellorobot/zh-common-sense-corpus
- 模型已发布：huggingface.co/hellorobot/zh-common-sense-100m-v2
- 实例已关机并释放，停止计费。
- 结论：数据量提升语言建模，但常识探针未提升、弃答行为未出现；配比比总量重要。

## 2026-11-30 05:40 | v3 | 立项与实例
- 用户反馈：v2 有重复、数据源单一、数据量太小、模型太小。
- 新实例 pro-7959726b6cc7（4080S-32G，226GB 盘，96 核）；北京区下载速度：
  HF 直连 15.5MB/s（v2 所在区只有 1.2MB/s，这是关键差异）。
- 下载计划：SkyPile 110 分片 + FineWeb-2 中文 4 分片 + 维基中文 6 分片 ≈ 150GB。

## 2026-11-30 05:50 | v3 | 管线代码
- `build_unique.py`：全局去重、只存一份、按 bucket 打标。
- `pack_by_bucket.py`：每个 bucket 单独 bin。
- `train/data_weighted.py` + `train_weighted.py`：按层级权重采样，不再物理重复。
- `configs/v3_236m.toml`：236M 模型，30k 步 ≈ 9.8 亿 tokens。

## 2026-11-30 08:45 | v3 | 多源下载与清洗完成
- 120 个文件、186.7GB 原始（SkyPile 110 + FineWeb-2 中文 4 + 维基中文 6），约 1 小时下完。
- 过滤保留 21GB parquet（120 个 part），保留率约 19%；原始文件边过滤边删除。
- **唯一化**：1,094 万训练 + 11 万验证篇唯一文档，**81 亿字符（约 50 亿 tokens）**；
  来源：skypile 902 万、fineweb2 172 万、wikipedia 30 万；13GB parquet。
- 物理重复已彻底去掉：现在每篇只存一份，训练时按 bucket 权重采样。

## 2026-11-30 09:25 | v3 | 训练启动
- v3 236M（d=1024 / 18 层 / 16 头 / FFN 2816），30k 步 × 32,768 tokens ≈ 9.8 亿 tokens。
- 4080S 上 30,200 tokens/s，约 8.6 小时；预计 18:00 前后完成。

## 2026-11-30 10:00 | 决策变更
- 用户要求：训练完成后**关机但不释放**实例，保留数据和环境，后续在同一台机器上做
  SFT / RL / 视觉等实验，避免反复下载。
- 因此训练完成后只调用 power_off；数据（unique parquet 13GB、tokenized bins ~10GB、
  checkpoints）保留在 /root/autodl-tmp，实例磁盘继续保留。
- 关机后只产生存储费用，不再产生 GPU 费用。

## 2026-11-30 13:50 | mid-training 决策
- 结论：需要。v3 的 SFT 数据仅 ~7 万条（500 万 tokens），不足以改变 236M 模型行为；
  用 CQIA 问答 + 维基 + 回放做 mid-training（~1 亿 tokens，lr 1e-4 退火），再 SFT。
- 已排队：v3 训练结束后自动 build_mid → pack → mid 训练 3000 步 → SFT 2 epoch → 样例。
- 依据：arXiv:2510.14865（midtraining 桥接分布）、arXiv:2403.08763（继续预训练要
  LR 再衰减 + 回放）、arXiv:2004.10964（Don't Stop Pretraining）、Llama 3 annealing。

## 2026-12-01 01:55 | 汇总与续训准备
- v3 唯一化数据（50 亿 tokens）→ 基座 236M（BPB 1.140 / 探针 47.1%）→ mid（失败，已记录）
  → SFT（探针 38.8%，弃答 15%）→ 本地 identity 微调（作者：魏德良，34 分钟）
- 实例已 release，余额 ¥75.46；所有模型/数据/日志在 HuggingFace（含 logs 仓库 22 个文件）
- 本地 7863 测试站支持流式对话、历史开关、v3/mid/SFT/SFT+自我认知四个模型
- 续训方案已备好：`configs/v3_continue.toml`（lr 1e-4→1e-5，30k 步≈10 亿 tokens）、
  `train_weighted.py --init-from`、`scripts/remote_continue_v3.sh`（新机器一键重建 bins+续训）
- 待用户确认是否开新实例跑「续训 20 亿 tokens」实验

## 2026-12-01 10:10 | 数据研究（本地）
- 抽查 1 个 SkyPile 分片 6 万篇：style 过滤直接丢 65.4%，分类器阈值 0.8 后总保留约 19%
- 人工看 50 篇：长文被误杀（冰心/科普/劳动法），SEO/软文漏过（思想汇报、八卦拼接），
  TF-IDF 学到的是文体不是有用性
- 方案写入 docs/16-data-plan.md：规则粗筛（分段落、放宽长度）→ Qwen2.5-7B 标注 2 万条
  → fastText 蒸馏分类器 → 段落级去重 → 分桶 tokenize
- 目标 600–800GB raw → 100–150GB 文本（25–40B tokens），匹配 1B 模型
- 脚本已备：data/scripts/label_quality.py（teacher 标注）、train_quality_clf.py（fastText）

## 2026-12-01 10:05 | 推理研究（本地）
- profiler：每 token 737 个 CUDA kernel、13.6ms，GEMV 约 120 次/token
- 理论下限 5ms/token（200 tok/s），当前 13.6ms 说明调度开销约 2.7×
- 量化实测：fp32 74 tok/s、NF4 24、int8 14 —— 量化省显存不省延迟
- 记录：笔记本 GPU 空闲降频会误导基准，必须先预热 100 token
- 下一步：CUDA Graph（2–4×）或 Web 端并发批处理
