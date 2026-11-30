#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
git pull -q
mkdir -p logs
nohup bash scripts/remote_after_v3.sh > logs/nohup_after_wrap.log 2>&1 &
echo "after-pipeline started $!"
sleep 10
tail -3 logs/nohup_after_wrap.log 2>/dev/null
