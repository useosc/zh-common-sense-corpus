#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
git pull -q
mkdir -p logs data/sources
nohup /root/miniconda3/envs/cs/bin/python scripts/download_sources.py --skypile 110 --fineweb 4 --wiki 6 --workers 8 \
  > logs/nohup_download_v3.log 2>&1 &
echo "download started $!"
sleep 20
tail -5 logs/nohup_download_v3.log
