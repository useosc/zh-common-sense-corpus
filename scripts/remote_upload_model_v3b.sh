#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
cat > /root/autodl-tmp/card_v3.md <<'EOF'
# zh-common-sense-236m-v3

236.4M 中文模型：d=1024 / 18 层 / 16 头 / KV 4 / FFN 2816，tied embeddings。

- 数据：hellorobot/zh-common-sense-corpus-v3（1,094 万唯一文档，约 50 亿 tokens，
  按层级加权采样）
- 训练：AutoDL 4080S-32G，30k 步 × 32,768 tokens ≈ 9.8 亿 tokens，约 9 小时
- 验证：loss 3.61 / ppl 37.0 / BPB 1.140
- 常识探针（85 题）：47.1%
- 弃答率：0%（U 切片占比低，未学会“不知道”）

注意：`tokenizer.json` 必须与 `pytorch_model.pt` 一起使用。
EOF
$PY scripts/upload_model_resumable.py --repo hellorobot/zh-common-sense-236m-v3 \
  --files checkpoints/model_v3/best.pt tokenizer/artifacts/tokenizer.json \
  --card /root/autodl-tmp/card_v3.md
