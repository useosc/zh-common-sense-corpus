#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
echo "== log =="
tail -6 logs/nohup.log
echo "== raw shards =="
ls data/sources/skypile 2>/dev/null | wc -l
du -sh data/sources/skypile 2>/dev/null
echo "== disk =="
df -h / | tail -1
echo "== gpu =="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
