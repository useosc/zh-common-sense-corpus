# PROGRESS — 中文常识数据集 v2

## 2026-11-29 18:30 | P0 | 立项
- 用户目标：建立可复用的"常识基础数据集"（≥10 亿 tokens 量级），并加入"知道自己
  不知道"的弃答切片；之后只训练一个小模型，不做对照组。
- 本地：D 盘 250GB 可用；HF 下载走 hf-mirror（~18MB/s）；huggingface.co 直连不可达
  （因此 HF 上传需重试/换网络，脚本已备）。
- AutoDL：本机无账号/API token，无法代租；先本地跑通，提供 runbook。

## 2026-11-29 18:34 | P1 | 下载开始
- SkyPile 分片 0005–0063（59 个，约 70GB）+ 已有 5 个硬链接 = 64 个分片。
- 目标：77GB 原始 → 过滤后约 10–20 亿 tokens。

## 2026-11-29 18:40 | P1 | 合成切片
- facts.py（150 条）复用，生成 T0-T3 合成语料。
- 新增 `synth_unknown.py`：30 个专业主题 × 50 种问法/弃答组合，U 切片 1.2 万条
  （唯一 3,016 条），x4 重复。
- 文献：Kadavath 2022 (arXiv:2207.05221)、Yin 2023 (arXiv:2305.18153)、
  AbstentionBench 2025 (arXiv:2506.09038)。

## NEXT
1. 下载完成后跑 `filter_web_v2.py --workers 10 --delete-raw`（预计 2–4 小时）。
2. build_corpus_v2 → tokenizer（32k 中文）→ pack。
3. 训练 100M（本地，3–5 亿 tokens）；同时尝试 HF 上传（token 走环境变量）。
4. 评测：常识探针 + 弃答率/误拒率；写文档；推送 GitHub。
