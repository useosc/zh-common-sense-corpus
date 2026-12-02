#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f 'scripts/full_driver.sh' 2>/dev/null || true
pkill -f 'scripts/full_download' 2>/dev/null || true
pkill -f 'scripts/remote_watchdog.sh' 2>/dev/null || true
pkill -x aria2c 2>/dev/null || true
sleep 3
sed -i 's/\r$//' scripts/full_driver.sh scripts/remote_watchdog.sh scripts/full_download_aria.py
sed -i 's/--workers 12/--workers 24/' scripts/full_driver.sh
grep -n 'full_download_aria' scripts/full_driver.sh
nohup bash scripts/remote_watchdog.sh > logs/nohup_watchdog.log 2>&1 &
sleep 1
nohup bash scripts/full_driver.sh 120 483 >> logs/nohup_full.log 2>&1 &
sleep 8
echo "drivers $(pgrep -fc 'scripts/full_driver.sh' || true)"
tail -2 logs/nohup_full.log
