#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
source /etc/network_turbo >/dev/null 2>&1 || true
PY=/root/miniconda3/envs/cs/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_ENDPOINT=https://hf-mirror.com
exec 9>/tmp/run_full_v3.lock
flock -n 9 || { echo "already running"; exit 0; }
for ((start=0; start<240; start+=40)); do
  end=$((start+40)); [ $end -gt 240 ] && end=240
  echo "[$(date +%H:%M:%S)] wave $start:$end"
  $PY scripts/hf_download_wave.py --start $start --end $end --workers 32 2>&1 | tail -3
  echo "[$(date +%H:%M:%S)] filter $start:$end"
  $PY data/scripts/filter_full.py --dir data/sources/wave --out data/processed/full --workers 12 --keep-ridge 1.5 2>&1 | tail -3
  rm -f data/sources/wave/*.jsonl data/sources/wave/*.parquet
  df -h / | tail -1
done
$PY data/scripts/make_tokenizer_sample.py 2>&1 | tail -2
$PY tokenizer/train_tok.py --dir data/processed/full_sample --mb 150 2>&1 | tail -3
echo "[$(date +%H:%M:%S)] ALL_WAVES_DONE"
