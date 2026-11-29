# 03 — AutoDL 云端跑法（runbook）

## 为什么去云端

- 公司电脑不适合下载/存放 70GB+ 语料，也不适合长时间占 GPU。
- AutoDL 有学术加速（`source /etc/network_turbo`），可直连 github.com 与
  huggingface.co，因此**云端既能下载 SkyPile，也能上传 HuggingFace**。
- AutoDL 官方有开放 API（控制台 → 设置 → 开发者 Token），支持实例管理；但需要
  实名认证的账号和余额，我无法代注册/代付。

## 机器建议

| 用途 | 配置 | 说明 |
|---|---|---|
| 数据下载+过滤 | CPU 16 核 / 内存 64GB / 数据盘 100GB | 过滤是 CPU 密集型，不需要 GPU |
| 训练 100M | 1×4090 24GB 或 3090 24GB | 数据盘 100GB（原始 73GB + 处理产物） |
| 全流程 | 1×4090 + 数据盘 150GB | 下载、过滤、训练串行，约 8–12 小时 |

成本（以实时价为准）：4090 约 ¥2–3/小时，数据盘约 ¥0.5/GB/月；一次全流程大约
¥20–40。

## 需要的信息（二选一）

1. **开发者 Token**（推荐）：AutoDL 控制台 → 设置 → 开发者 Token。我可以用官方 API
   创建实例、执行命令、回收实例。
2. **SSH 登录信息**：实例的 `ssh -p PORT root@region-xx.autodl.com` 和密码。我可以
   直接 SSH 进去跑（本机到 AutoDL 的 22 端口是否放行需要实测）。

## 一键命令（拿到机器后）

```bash
# 实例内
cd /root/autodl-tmp
git clone https://github.com/useosc/zh-common-sense-corpus.git
cd zh-common-sense-corpus
export HF_TOKEN=hf_xxx
bash scripts/cloud_run.sh /root/autodl-tmp/zh-common-sense-corpus
```

脚本会依次：下载 61 个 SkyPile 分片 → 过滤（删除原始分片省盘）→ 合成切片 →
组料 → 32k tokenizer → 打包 → 训练 100M（最多 15 小时）→ 探针/弃答/BPB 评测 →
上传 HuggingFace。

## 磁盘规划

| 阶段 | 占用 |
|---|---|
| 原始分片（61 个） | ~73 GB |
| 过滤中间 parquet | ~6 GB |
| 过滤后删除原始 | -73 GB |
| tokenized（2B tokens uint16） | ~4 GB |
| checkpoints | ~3 GB |
| 峰值 | ~85 GB（数据盘 100GB 足够） |

## 本机已完成的部分（不要再下载）

- 2026-11-29 已在本地完成 61 个分片的下载与过滤（之后按要求停止），产物：
  `data/processed/web_common.parquet`（5.9GB，503.9 万篇，36.7 亿字符，约 23 亿 tokens）。
- 原始分片已删除，本机不再保留 73GB 原始数据。
