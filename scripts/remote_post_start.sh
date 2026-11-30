#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
pkill -f remote_post_v3.sh 2>/dev/null || true
sleep 1
cd /root/autodl-tmp/zh-common-sense-corpus
git fetch -q origin && git reset --hard -q origin/main
nohup bash scripts/remote_post_v3.sh > logs/nohup_post_v3.log 2>&1 &
echo "post-v3 started $!"
sleep 5
tail -3 logs/nohup_post_v3.log 2>/dev/null
