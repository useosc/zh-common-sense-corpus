#!/usr/bin/env bash
# Build the mid-training corpus NOW (CPU-only) while v3 trains on GPU.
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
git fetch -q origin && git reset --hard -q origin/main
PY=/root/miniconda3/envs/cs/bin/python
mkdir -p logs data/mid
(
  echo "[$(date +%H:%M:%S)] build mid corpus"
  $PY data/scripts/build_mid.py
  echo "[$(date +%H:%M:%S)] pack mid"
  $PY data/scripts/pack_v2.py --dir data/mid --out data/tokenized_mid
  echo "[$(date +%H:%M:%S)] MID_DATA_DONE"
  cat data/tokenized_mid/meta.json
  du -sh data/mid data/tokenized_mid
) > logs/nohup_mid_prep.log 2>&1 &
echo "mid prep started $!"
