#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f 'scripts/run_full.sh' 2>/dev/null || true
pkill -f 'scripts/watch_full.sh' 2>/dev/null || true
pkill -f 'data/scripts/filter_full.py' 2>/dev/null || true
sleep 3
# limit BLAS threads per worker to avoid oversubscription
if ! grep -q OPENBLAS_NUM_THREADS scripts/run_full.sh; then
  sed -i 's|^exec 9>/tmp/run_full.lock|export OMP_NUM_THREADS=1\nexport OPENBLAS_NUM_THREADS=1\nexport MKL_NUM_THREADS=1\nexec 9>/tmp/run_full.lock|' scripts/run_full.sh
fi
grep -n 'NUM_THREADS' scripts/run_full.sh
nohup bash scripts/watch_full.sh > logs/nohup_watchdog.log 2>&1 &
sleep 1
nohup bash scripts/run_full.sh >> logs/run_full.log 2>&1 &
echo "restarted $(date +%H:%M:%S)"
sleep 20
pgrep -fc 'data/scripts/filter_full.py' || true
