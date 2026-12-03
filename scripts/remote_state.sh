#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
echo "filter procs:"; ps aux | grep 'data/scripts/filter_full.py' | grep -v grep | wc -l
echo "download procs:"; ps aux | grep 'hf_download_wave' | grep -v grep | wc -l
echo "parts: $(ls data/processed/full | wc -l)"
echo "wave raw: $(du -sh data/sources/wave | cut -f1)"
tail -2 logs/run_v3.log
date
