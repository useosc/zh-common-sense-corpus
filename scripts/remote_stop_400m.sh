#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f 'remote_start_[4]00m.sh' 2>/dev/null || true
pkill -f 'train/[t]rain.py' 2>/dev/null || true
sleep 2
echo "waiter/train stopped"
echo "tokenize log:"; tail -2 logs/tokenize.log
du -sh data/processed/v4 2>/dev/null
test -f data/processed/v4/meta.json && echo META_READY
