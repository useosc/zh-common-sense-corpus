#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
chmod +x scripts/checkpoint_watch.sh
nohup bash scripts/checkpoint_watch.sh > logs/nohup_ckpt_watch.log 2>&1 &
echo "checkpoint watcher $!"
