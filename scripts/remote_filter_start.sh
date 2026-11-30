#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f download_sources.py 2>/dev/null || true
mkdir -p logs data/processed
nohup /root/miniconda3/envs/cs/bin/python data/scripts/filter_v3.py --workers 20 --delete-raw \
  > logs/nohup_filter_v3.log 2>&1 &
echo "filter started $!"
sleep 30
tail -6 logs/nohup_filter_v3.log
df -h / | tail -1
