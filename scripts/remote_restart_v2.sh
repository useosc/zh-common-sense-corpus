#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f 'scripts/watch_full.sh' 2>/dev/null || true
pkill -f 'scripts/run_full.sh' 2>/dev/null || true
pkill -f 'scripts/full_download_aria.py' 2>/dev/null || true
pkill -x aria2c 2>/dev/null || true
sleep 3
rm -f data/sources/wave/*.part

cat > scripts/run_full.sh <<'EOF'
#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
source /etc/network_turbo >/dev/null 2>&1 || true
PY=/root/miniconda3/envs/cs/bin/python
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
exec 9>/tmp/run_full.lock
flock -n 9 || { echo "already running"; exit 0; }
for ((start=0; start<483; start+=120)); do
  end=$((start+120)); [ $end -gt 483 ] && end=483
  echo "[$(date +%H:%M:%S)] wave $start:$end"
  $PY scripts/full_download_aria.py --start $start --end $end --workers 24 2>&1 | tail -4
  echo "[$(date +%H:%M:%S)] filter $start:$end"
  $PY data/scripts/filter_full.py --dir data/sources/wave --out data/processed/full --workers 64 --keep-ridge 1.5 2>&1 | tail -4
  df -h / | tail -1
done
$PY data/scripts/make_tokenizer_sample.py 2>&1 | tail -3
$PY tokenizer/train_tok.py --dir data/processed/full_sample --mb 150 2>&1 | tail -4
echo "[$(date +%H:%M:%S)] ALL_WAVES_DONE"
EOF

cat > scripts/watch_full.sh <<'EOF'
#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
while true; do
  sleep 120
  if grep -q "ALL_WAVES_DONE" logs/run_full.log 2>/dev/null; then exit 0; fi
  if ! pgrep -f "scripts/run_full.sh" >/dev/null; then
    echo "[$(date +%H:%M:%S)] restart run_full" >> logs/watchdog.log
    nohup bash scripts/run_full.sh >> logs/run_full.log 2>&1 &
  fi
done
EOF

sed -i 's/\r$//' scripts/run_full.sh scripts/watch_full.sh
nohup bash scripts/watch_full.sh > logs/nohup_watchdog.log 2>&1 &
sleep 1
nohup bash scripts/run_full.sh > logs/run_full.log 2>&1 &
sleep 12
echo "run_full: $(pgrep -fc 'scripts/run_full.sh')"
echo "downloader: $(pgrep -fc full_download_aria)"
echo "aria: $(pgrep -c -x aria2c || true)"
tail -2 logs/run_full.log
