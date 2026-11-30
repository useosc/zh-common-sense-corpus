#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
$PY scripts/upload_model_resumable.py --repo hellorobot/zh-common-sense-236m-v3-sft \
  --files checkpoints/sft_v3/archive/step_004000.pt
