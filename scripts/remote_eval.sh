#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; [ -f /root/autodl-tmp/.env ] && . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
git pull -q
PY=/root/miniconda3/envs/cs/bin/python
CKPT=checkpoints/model_v2_cloud/best.pt
$PY eval/mc_probe.py --ckpt "$CKPT" --tag v2 2>&1 | tail -6
$PY eval/abstention.py --ckpt "$CKPT" --tag v2 2>&1 | tail -8
