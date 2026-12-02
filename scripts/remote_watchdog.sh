#!/usr/bin/env bash
# Watch the full-corpus driver: restart it if it dies or stalls.
cd /root/autodl-tmp/zh-common-sense-corpus
LOG=logs/watchdog.log
DL=logs/full_download.log
say() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG"; }

say "watchdog start"
while true; do
  sleep 120
  if grep -q "ALL_WAVES_DONE" logs/nohup_full.log 2>/dev/null; then
    say "driver done, watchdog exit"; exit 0
  fi
  if ! pgrep -f "scripts/full_driver.sh" >/dev/null; then
    say "driver not running -> restart"
    nohup bash scripts/full_driver.sh 120 483 >> logs/nohup_full.log 2>&1 &
    sleep 30
    continue
  fi
  # stall check: download log not updated for 20 min
  if [ -f "$DL" ]; then
    age=$(( $(date +%s) - $(stat -c %Y "$DL") ))
    if [ "$age" -gt 1200 ]; then
      say "download stalled ${age}s -> restart wave"
      pkill -f "scripts/full_driver.sh"
      pkill -f "scripts/full_download.py"
      sleep 5
      nohup bash scripts/full_driver.sh 120 483 >> logs/nohup_full.log 2>&1 &
    fi
  fi
done
