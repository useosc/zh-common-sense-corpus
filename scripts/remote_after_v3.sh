#!/usr/bin/env bash
# After filtering: unique build -> tokenizer -> per-bucket pack -> training.
set -uo pipefail
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
LOG=logs/nohup_after_v3.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
PY=/root/miniconda3/envs/cs/bin/python

say "waiting for filter"
while pgrep -f filter_v3.py >/dev/null; do sleep 60; done
say "filter finished"

say "build unique corpus"
$PY data/scripts/build_unique.py 2>&1 | tee -a "$LOG"

say "train tokenizer on unique corpus"
$PY tokenizer/train_tok.py --dir data/processed/unique --mb 120 2>&1 | tee -a "$LOG"

say "pack by bucket"
$PY data/scripts/pack_by_bucket.py 2>&1 | tee -a "$LOG"

say "train v3 236M"
$PY train/train_weighted.py --config configs/v3_236m.toml --max-minutes 900 2>&1 | tee -a "$LOG"

say "eval"
CKPT=checkpoints/model_v3/best.pt
[ -f "$CKPT" ] || CKPT=checkpoints/model_v3/last.pt
$PY eval/mc_probe.py --ckpt "$CKPT" --tag v3 2>&1 | tee -a "$LOG"
$PY eval/abstention.py --ckpt "$CKPT" --tag v3 2>&1 | tee -a "$LOG"
$PY eval/evaluate.py --ckpt "$CKPT" --tag v3 --data-dir data/tokenized_v2 2>&1 | tee -a "$LOG"
say "AFTER_V3_DONE"
