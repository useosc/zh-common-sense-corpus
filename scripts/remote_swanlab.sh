#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
set -a; . /root/autodl-tmp/.env; set +a
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
/root/miniconda3/envs/cs/bin/pip install -q swanlab 2>&1 | tail -2
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
git pull -q
nohup /root/miniconda3/envs/cs/bin/python scripts/swanlab_sidecar.py \
  --metrics checkpoints/model_v3/metrics.jsonl --run v3-236m > logs/swanlab.log 2>&1 &
echo "sidecar started $!"
sleep 20
tail -5 logs/swanlab.log
