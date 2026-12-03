# 20 — v4 全量清洗时间线（2026-12-03 复盘）

> 目的：给以后估算"清洗 300GB 要多久"提供真实数据。
> 实例：AutoDL 4080S-32G，**cgroup CPU 配额 12 核**，521GB 磁盘，hf-mirror 下载。

## 总览

| 阶段 | 开始 | 结束 | 耗时 | 产出 |
|---|---|---|---|---|
| 环境搭建（新实例） | 01:31 | 01:49 | 18 分钟 | conda cs、脚本、模型 |
| 下载 6 波 | 01:49:17 | 10:36:10 | **5 小时 44 分**（累计） | 341.6GB raw |
| 过滤 6 波 | 02:44:41 | 11:13:48 | **3 小时 15 分**（累计） | 71GB parquet |
| tokenizer 训练 | 11:13:56 | 11:20:24 | **6 分 28 秒** | vocab 32768 |
| tokenize → bins | 11:45（首个 frag 11:56） | 15:43:03 | **3 小时 58 分** | 56.4GB train.bin + 0.56GB val.bin |
| **总计（墙钟）** | 01:49 | 15:43 | **13 小时 54 分** | **28.5B tokens** |

## 分波明细

| 波次 | 下载开始 | 下载量 | 下载耗时 | 过滤耗时 |
|---|---|---|---|---|
| 0:40 | 01:49:17 | 43.5GB | 55 分钟 | 25 分钟 |
| 40:80 | 03:09:41 | 52.3GB | 57 分钟 | 30 分钟 |
| 80:120 | 04:32:30 | 54.8GB | 54 分钟 | 34 分钟 |
| 120:160 | 06:00:33 | 61.5GB | 61 分钟 | 35 分钟 |
| 160:200 | 07:36:04 | 62.7GB | 61 分钟 | 34 分钟 |
| 200:240 | 09:14:05 | 66.8GB | 82 分钟 | 约 37 分钟 |

- 下载平均速度：**16.5MB/s**（32 并发 + hf-mirror，受 HF 限速和超时重试影响）
- 过滤吞吐：**4,300 docs/s**（12 核，约 360 docs/s/核）
- 过滤总量：119,271,932 篇 → 保留 46,662,394 篇（**39.1%**）
- parquet 压缩比：341.6GB raw → 71GB parquet（约 4.8:1）

## 费用

| 项 | 时长 | 费用 |
|---|---|---|
| 本次实例（含 tokenize） | 约 13.5h | 约 ¥22 |
| 之前丢弃的实例 + 闲置实例 | 约 9h | 约 ¥15 |
| **合计** | — | **约 ¥37** |

## 教训（已写进 runbook 的忽略项）

| 问题 | 代价 | 结论 |
|---|---|---|
| 误用 `adl_release.py` 释放原实例 | ¥10 + 7 小时 | 释放必须显式 UUID |
| 误创建闲置实例 | ¥6 | 创建前先 list |
| aria2 下载不稳定 | 3 小时 | 用 `hf_hub_download` + 镜像 |
| 12 核配额被误认为 96 核 | 过滤慢 5 倍 | 看 `/sys/fs/cgroup/cpu.max` |
| reranker 全量重排 | 0（已止损） | 355 docs/s，只适合 core 子集 |

## 换算表（以后估算用）

| 目标 raw | 下载 | 过滤 | tokenize | 墙钟 | 费用 |
|---|---|---|---|---|---|
| 100GB | 1.7h | 1h | 1h | 约 4h | ¥7 |
| 300GB | 5h | 3h | 3h | 约 11h | ¥18 |
| 700GB | 12h | 7h | 7.5h | 约 26h | ¥42 |

（12 核配额下；若换成 96 核真配额，过滤可快约 8 倍，墙钟约减半。）

## 最终产出（2026-12-03 15:43）

| 项 | 值 |
|---|---|
| 原始文档 | 119,271,932 |
| 保留文档 | 46,662,394（39.1%） |
| parquet | 71GB，239 个 part |
| tokenizer | vocab 32768，sha256 `12e21c49...` |
| tokens_train | **28,183,728,094（28.2B）** |
| tokens_val | 281,510,901（0.28B） |
| train.bin | 56.37GB（uint16） |
| val.bin | 0.56GB |
| tokenize 耗时 | 14,283 秒（3h58m） |
| tokenize 吞吐 | 约 1.97M tokens/s |
| 实例费用（本次） | 约 ¥22 |

产物位置（云端，关机保留）：

- `data/processed/full/`：71GB parquet
- `data/processed/v4/train.bin`、`val.bin`、`meta.json`
- `tokenizer/v4/tokenizer.json`

HF 备份：

- 清洗数据：`hellorobot/zh-common-sense-corpus-clean`（239 part）
- tokenizer + meta：`hellorobot/zh-common-sense-logs`
- 过滤模型：`hellorobot/zh-common-sense-logs`（ngram）、`zh-common-sense-filter-reranker`（reranker）

## bins 上传 HF（2026-12-03 17:06）

tokenized bins 已分片上传，避免只存在实例磁盘：

- 仓库：`hellorobot/zh-common-sense-corpus-v4-tokens`
- 分片：`train_00`–`train_26`（每片 2GiB，最后一片较小，共 27 片）
- 另有：`val.bin`（0.56GB）、`meta.json`、`tokenizer_v4.json`、`README.md`
- 总量：56.93GB，上传平均 42.3MB/s，约 22 分钟
- 使用方式：按文件名顺序 `cat train_* > train.bin`

注：分片命名没有 `.bin` 后缀（`split` 默认行为），拼接时用 `cat train_*`。
