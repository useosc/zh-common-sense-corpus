#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
echo "parts: $(ls data/processed/full | wc -l)"
echo "workers: $(pgrep -fc 'data/scripts/filter_full.py')"
for p in $(pgrep -f 'data/scripts/filter_full.py' | head -3); do
  awk -v pid=$p '{printf "pid %s utime %s state %s\n", pid, $14, $3}' /proc/$p/stat
done
ls -lt data/processed/full | head -2
tail -3 logs/run_full.log
df -h / | tail -1
date
