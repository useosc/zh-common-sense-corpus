#!/usr/bin/env bash
# Cloud training-only run: assumes data/processed/*.parquet already uploaded.
set -uo pipefail
cd /root/autodl-tmp/zh-common-sense-corpus
LOG=logs/cloud_train.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

source /etc/network_turbo >/dev/null 2>&1 || true
set -a; [ -f /root/autodl-tmp/.env ] && . /root/autodl-tmp/.env; set +a
PY=${PY:-/root/miniconda3/envs/cs/bin/python}
say "python: $($PY -V 2>&1)"

ls data/processed/train-*.parquet | wc -l | xargs say "train shards:"
du -sh data/processed/synth*.jsonl.gz data/processed/train-*.parquet 2>/dev/null | tail -3 | tee -a "$LOG"

say "tokenizer"
$PY tokenizer/train_tok.py 2>&1 | tee -a "$LOG"

say "pack"
$PY data/scripts/pack_v2.py 2>&1 | tee -a "$LOG"

say "train"
$PY train/train.py --config configs/v2_100m_cloud.toml --max-minutes 600 2>&1 | tee -a "$LOG"

CKPT=checkpoints/model_v2_cloud/best.pt
[ -f "$CKPT" ] || CKPT=checkpoints/model_v2_cloud/last.pt
say "eval $CKPT"
$PY eval/mc_probe.py --ckpt "$CKPT" --tag v2 2>&1 | tee -a "$LOG"
$PY eval/abstention.py --ckpt "$CKPT" --tag v2 2>&1 | tee -a "$LOG"
$PY eval/evaluate.py --ckpt "$CKPT" --tag v2 --data-dir data/tokenized_v2 2>&1 | tee -a "$LOG"

if [ -n "${HF_TOKEN:-}" ]; then
  say "upload dataset to HuggingFace"
  $PY scripts/upload_hf.py --repo "${HF_REPO:-hellorobot/zh-common-sense-corpus}" 2>&1 | tee -a "$LOG"
fi
say "CLOUD_TRAIN_DONE"
