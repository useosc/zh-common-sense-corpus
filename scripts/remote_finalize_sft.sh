#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
echo "== eval sft =="
$PY eval/mc_probe.py --ckpt checkpoints/sft_v3/best.pt --tag sft 2>&1 | tail -4
$PY eval/abstention.py --ckpt checkpoints/sft_v3/best.pt --tag sft 2>&1 | tail -6
cat > /root/autodl-tmp/card_sft.md <<'EOF'
# zh-common-sense-236m-v3-sft

在 zh-common-sense-236m-v3 上做 SFT 的对话模型（**不经过 mid**）。

- 基座：hellorobot/zh-common-sense-236m-v3
- SFT 数据：hellorobot/zh-common-sense-sft-v1（15.2 万条，ChatML 模板）
- 训练：2 epoch，lr 2e-5 余弦，bs 8×4，约 86 分钟，4080S
- 监督：只算 assistant token，做了 next-token shift
- 对话模板：`<|im_start|>role\ncontent<|im_end|>`

事实性和去重复仍弱（236M 规模限制），主要用于验证数据管线与对话格式。
EOF
echo "== upload =="
$PY scripts/upload_model_resumable.py --repo hellorobot/zh-common-sense-236m-v3-sft \
  --files checkpoints/sft_v3/best.pt tokenizer/artifacts/tokenizer.json \
  --card /root/autodl-tmp/card_sft.md
echo "== samples =="
cat docs/11-sft-samples.md
