#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
cat > scripts/watch_v3.sh <<'EOF'
#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
while true; do
  sleep 120
  if grep -q "ALL_WAVES_DONE" logs/run_v3.log 2>/dev/null; then exit 0; fi
  if ! pgrep -f "scripts/run_full_v3.sh" >/dev/null; then
    echo "[$(date +%H:%M:%S)] restart run_full_v3" >> logs/watchdog.log
    nohup bash scripts/run_full_v3.sh >> logs/run_v3.log 2>&1 &
  fi
done
EOF
sed -i 's/\r$//' scripts/run_full_v3.sh scripts/watch_v3.sh scripts/hf_download_wave.py data/scripts/filter_full.py
nohup bash scripts/watch_v3.sh > logs/nohup_watchdog.log 2>&1 &
sleep 1
nohup bash scripts/run_full_v3.sh > logs/run_v3.log 2>&1 &
sleep 15
echo "run: $(pgrep -fc 'scripts/run_full_v3.sh') dl: $(pgrep -fc hf_download_wave)"
tail -3 logs/run_v3.log
