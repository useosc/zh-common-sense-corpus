#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f cloud_run.sh 2>/dev/null || true
pkill -f download_parallel 2>/dev/null || true
sleep 2
du -sh data/sources/skypile 2>/dev/null
echo stopped
