#!/usr/bin/env bash
# Full-corpus pipeline: wave download -> filter -> next wave.
# Usage: bash scripts/full_driver.sh 120
set -uo pipefail
cd /root/autodl-tmp/zh-common-sense-corpus
source /etc/network_turbo >/dev/null 2>&1 || true
PY=/root/miniconda3/envs/cs/bin/python
exec 9>/tmp/full_driver.lock
flock -n 9 || { echo 'driver already running'; exit 0; }
WAVE=${1:-120}
TOTAL=${2:-483}
LOG=logs/full_driver.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "driver start wave=$WAVE total=$TOTAL"
for ((start=0; start<TOTAL; start+=WAVE)); do
  end=$((start+WAVE)); [ $end -gt $TOTAL ] && end=$TOTAL
  say "== wave $start:$end =="
  $PY scripts/full_download.py --start $start --end $end --workers 24 2>&1 | tail -20 | tee -a "$LOG"
  say "filter wave $start:$end"
  $PY data/scripts/filter_full.py --dir data/sources/wave --out data/processed/full --workers 64 --keep-ridge 1.5 2>&1 | tail -30 | tee -a "$LOG"
  df -h / | tail -1 | tee -a "$LOG"
done
say "ALL_WAVES_DONE"
say "build tokenizer sample + train tokenizer"
$PY data/scripts/make_tokenizer_sample.py 2>&1 | tee -a "$LOG"
$PY tokenizer/train_tok.py --dir data/processed/full_sample --mb 150 2>&1 | tee -a "$LOG"
say "TOKENIZER_DONE"

