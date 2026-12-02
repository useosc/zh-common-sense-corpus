#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f 'scripts/full_driver.sh' 2>/dev/null || true
pkill -f 'scripts/full_download' 2>/dev/null || true
pkill -f 'scripts/remote_watchdog.sh' 2>/dev/null || true
pkill -x aria2c 2>/dev/null || true
sleep 3
for f in scripts/full_driver.sh scripts/remote_watchdog.sh scripts/full_download_aria.py; do
  sed -i 's/\r$//' "$f"
done
echo "after kill: $(pgrep -fc 'scripts/full_driver.sh' || true) drivers"
nohup bash scripts/remote_watchdog.sh > logs/nohup_watchdog.log 2>&1 &
sleep 1
nohup bash scripts/full_driver.sh 120 483 >> logs/nohup_full.log 2>&1 &
sleep 8
echo "now: $(pgrep -fc 'scripts/full_driver.sh' || true) drivers"
tail -3 logs/nohup_full.log
