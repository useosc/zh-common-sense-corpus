#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f download_sources.py 2>/dev/null || true
sleep 1
git pull -q
mkdir -p logs data/sources
nohup /root/miniconda3/envs/cs/bin/python scripts/download_sources.py --workers 8 \
  > logs/nohup_download_v3.log 2>&1 &
echo "download started $!"
sleep 25
tail -6 logs/nohup_download_v3.log
