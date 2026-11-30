#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
git pull -q
mkdir -p logs data/sft data/sft_raw
(
  /root/miniconda3/envs/cs/bin/python scripts/download_sft.py
  /root/miniconda3/envs/cs/bin/python data/scripts/build_sft.py
  /root/miniconda3/envs/cs/bin/python data/scripts/inspect_sft.py
) > logs/nohup_sft.log 2>&1 &
echo "sft pipeline started $!"
sleep 15
tail -5 logs/nohup_sft.log
