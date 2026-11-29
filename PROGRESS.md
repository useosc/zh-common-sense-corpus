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
