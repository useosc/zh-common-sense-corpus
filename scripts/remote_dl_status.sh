#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
echo "== procs =="
pgrep -af download_sources | head -3
echo "== log =="
ls -l logs/nohup_download_v3.log 2>/dev/null
tail -5 logs/nohup_download_v3.log 2>/dev/null
echo "== sources =="
du -sh data/sources 2>/dev/null
find data/sources -type f | wc -l
echo "== disk =="
df -h / | tail -1
