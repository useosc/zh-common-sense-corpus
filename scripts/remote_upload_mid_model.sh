#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
cat > /root/autodl-tmp/card_mid.md <<'EOF'
# zh-common-sense-236m-v3-mid

v3 的 mid-training 检查点（继续预训练，不是对话模型）。

- 起点：hellorobot/zh-common-sense-236m-v3
- 数据：hellorobot/zh-common-sense-mid-v1（约 1.3 亿 tokens：CQIA 问答 + 维基 + 常识回放）
- 训练：3000 步 × 32,768 tokens，lr 1e-4 → 1e-5 余弦退火，4080S 上 57 分钟
- mid 验证集：loss 4.10 / ppl 60.3
- 用途：给 SFT 提供更接近问答分布的起点；它本身仍是续写模型

`tokenizer.json` 与 `pytorch_model.pt` 需配套使用。
EOF
$PY scripts/upload_model_resumable.py --repo hellorobot/zh-common-sense-236m-v3-mid \
  --files checkpoints/model_v3_mid/best.pt tokenizer/artifacts/tokenizer.json \
  --card /root/autodl-tmp/card_mid.md
