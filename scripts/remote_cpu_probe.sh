#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
p=$(pgrep -f 'data/scripts/filter_full.py' | head -1)
a=$(awk '{print $14}' /proc/$p/stat)
sleep 30
b=$(awk '{print $14}' /proc/$p/stat)
echo "ticks30=$((b-a)) (100=1 core)"
echo "parts=$(ls data/processed/full | wc -l)"
echo "workers=$(pgrep -fc 'data/scripts/filter_full.py')"
