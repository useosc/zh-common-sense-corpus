#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f 'scripts/watch_[v]3.sh' 2>/dev/null || true
pkill -f 'scripts/run_full_[v]3.sh' 2>/dev/null || true
pkill -f 'hf_[d]ownload_wave' 2>/dev/null || true
sleep 3
sed -i 's/\r$//' scripts/hf_download_wave.py scripts/run_full_v3.sh scripts/watch_v3.sh
nohup bash scripts/watch_v3.sh > logs/nohup_watchdog.log 2>&1 &
sleep 1
nohup bash scripts/run_full_v3.sh > logs/run_v3.log 2>&1 &
sleep 10
echo "run: $(pgrep -fc 'scripts/run_full_v3.sh') dl: $(pgrep -fc hf_download_wave)"
tail -2 logs/run_v3.log
