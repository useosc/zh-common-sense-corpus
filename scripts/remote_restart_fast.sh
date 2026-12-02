#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f 'remote_[w]atchdog' 2>/dev/null || true
pkill -f 'full_[d]river' 2>/dev/null || true
pkill -f 'full_[d]ownload' 2>/dev/null || true
pkill -x aria2c 2>/dev/null || true
sleep 3
sed -i 's/"-x", "8", "-s", "8"/"-x", "16", "-s", "16"/' scripts/full_download_aria.py
sed -i 's/--workers 6/--workers 12/' scripts/full_driver.sh
grep -n '"\-x"' scripts/full_download_aria.py
grep -n 'full_download' scripts/full_driver.sh
nohup bash scripts/remote_watchdog.sh > logs/nohup_watchdog.log 2>&1 &
sleep 2
nohup bash scripts/full_driver.sh 120 483 >> logs/nohup_full.log 2>&1 &
echo "restarted $(date +%H:%M:%S)"
sleep 15
tail -3 logs/nohup_full.log
