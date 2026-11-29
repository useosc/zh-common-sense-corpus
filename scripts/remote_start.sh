#!/usr/bin/env bash
# Start the cloud pipeline detached. Secrets come from the caller environment.
source /etc/network_turbo >/dev/null 2>&1 || true
pkill -f "pip install --no-cache-dir torch" 2>/dev/null || true
sleep 1
cd /root/autodl-tmp/zh-common-sense-corpus
export PY=${PY:-/root/miniconda3/envs/cs/bin/python}
export DL_WORKERS=${DL_WORKERS:-12}
export WORKERS=${WORKERS:-24}
export CONFIG=${CONFIG:-configs/v2_100m_cloud.toml}
nohup bash scripts/cloud_run.sh > logs/nohup.log 2>&1 &
echo "started pid $!"
sleep 20
tail -15 logs/nohup.log
