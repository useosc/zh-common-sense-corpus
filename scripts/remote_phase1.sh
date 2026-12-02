#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f 'scripts/watch_full.sh' 2>/dev/null || true
pkill -f 'scripts/run_full.sh' 2>/dev/null || true
pkill -f 'scripts/full_download_aria.py' 2>/dev/null || true
pkill -f 'scripts/hf_download_wave.py' 2>/dev/null || true
pkill -x aria2c 2>/dev/null || true
sleep 3
rm -f data/sources/wave/*.aria2 data/sources/wave/*.part
echo "phase1: filter existing $(ls data/sources/wave/*.jsonl 2>/dev/null | wc -l) files"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/root/miniconda3/envs/cs/bin/python data/scripts/filter_full.py --dir data/sources/wave --out data/processed/full --workers 64 --keep-ridge 1.5 2>&1 | tail -3
rm -f data/sources/wave/*.jsonl data/sources/wave/*.parquet
df -h / | tail -1
tail -2 data/processed/full/wave_meta.jsonl 2>/dev/null
