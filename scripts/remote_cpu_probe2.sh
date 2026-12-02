#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
pids=($(pgrep -f 'data/scripts/filter_full.py'))
echo "n=${#pids[@]}"
p=${pids[1]}
a=$(awk '{print $14}' /proc/$p/stat)
sleep 20
b=$(awk '{print $14}' /proc/$p/stat)
echo "worker $p ticks20=$((b-a)) (100=1 core)"
echo "parts=$(ls data/processed/full | wc -l)"
ls -lt data/processed/full | head -2
