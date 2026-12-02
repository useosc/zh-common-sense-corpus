#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
source /etc/network_turbo >/dev/null 2>&1 || true
PY=/root/miniconda3/envs/cs/bin/python
$PY scripts/full_download.py --start 0 --end 2 --workers 8 2>&1 | tail -5
$PY data/scripts/filter_full.py --dir data/sources/wave --out data/processed/full --workers 16 --keep-ridge 1.5 2>&1 | tail -8
du -sh data/processed/full data/sources/wave 2>/dev/null
df -h / | tail -1
