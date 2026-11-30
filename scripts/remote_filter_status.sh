#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
echo "== procs =="; pgrep -c -f filter_v3.py
echo "== log =="; tail -3 logs/nohup_filter_v3.log
echo "== parts =="; ls data/processed/part_*.parquet 2>/dev/null | wc -l
du -sh data/processed 2>/dev/null
echo "== raw =="; find data/sources -type f | wc -l; du -sh data/sources 2>/dev/null
echo "== disk =="; df -h / | tail -1
