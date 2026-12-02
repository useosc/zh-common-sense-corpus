#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
echo "parts: $(ls data/processed/full | wc -l)"
ls -lt data/processed/full | head -4
du -sh data/processed/full data/sources/wave
echo "workers: $(pgrep -fc 'data/scripts/filter_full.py')"
pids=$(pgrep -f 'data/scripts/filter_full.py' | head -5)
for p in $pids; do
  read -r _ comm _ _ _ _ _ _ _ _ _ _ _ ut st _ < /proc/$p/stat
  echo "pid=$p utime=$ut stime=$st state=$(awk '{print $3}' /proc/$p/stat)"
done
nproc
date
