#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
git pull -q
mkdir -p logs
(
  /root/miniconda3/envs/cs/bin/python data/scripts/build_sft.py
  /root/miniconda3/envs/cs/bin/python data/scripts/inspect_sft.py
) > logs/nohup_sft_build.log 2>&1 &
echo "build started $!"
