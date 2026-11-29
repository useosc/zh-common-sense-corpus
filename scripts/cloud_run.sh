#!/usr/bin/env bash
# One-shot cloud pipeline for AutoDL (or any Linux GPU box).
#
#   export HF_TOKEN=hf_xxx
#   bash scripts/cloud_run.sh
#
# Environment:
#   PY        python interpreter (default: python3, falls back to miniconda)
#   CONFIG    training config (default: configs/v2_100m_cloud.toml)
#   WORKERS   filter workers (default: 24)
#   SHARDS    number of SkyPile shards (default: 61)
set -uo pipefail

REPO=${1:-$(pwd)}
cd "$REPO"
LOG=logs/cloud_run.log
mkdir -p logs
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

PY=${PY:-python3}
command -v "$PY" >/dev/null 2>&1 || PY=/root/miniconda3/bin/python
CONFIG=${CONFIG:-configs/v2_100m_cloud.toml}
WORKERS=${WORKERS:-24}
SHARDS=${SHARDS:-61}
export DL_WORKERS=${DL_WORKERS:-8}

if [ -f /etc/network_turbo ]; then
  # shellcheck disable=SC1091
  source /etc/network_turbo || true
  say "network_turbo enabled"
fi
export PYTHONIOENCODING=utf-8
say "python: $PY ($($PY -V 2>&1))"

$PY -m pip install -q -r requirements.txt tomli 2>&1 | tail -2 | tee -a "$LOG"

if [ ! -f data/sources/filelist.txt ]; then
  say "fetching SkyPile file list"
  $PY - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi()
files = [f for f in api.list_repo_files("Skywork/SkyPile-150B", repo_type="dataset") if f.endswith(".jsonl")]
os.makedirs("data/sources", exist_ok=True)
open("data/sources/filelist.txt", "w").write("\n".join(files))
print("files:", len(files))
PY
fi

say "download shards (target $SHARDS)"
TARGET="$SHARDS" $PY scripts/download_parallel.py 2>&1 | tee -a "$LOG"

say "synthetic slices"
$PY data/scripts/synth.py 2>&1 | tee -a "$LOG"
$PY data/scripts/synth_unknown.py 2>&1 | tee -a "$LOG"

if [ ! -f data/processed/web_common.parquet ]; then
  say "filter web corpus ($WORKERS workers, delete raw)"
  $PY data/scripts/filter_web_v2.py --workers "$WORKERS" --delete-raw 2>&1 | tee -a "$LOG"
fi

say "build corpus"
$PY data/scripts/build_corpus_v2.py 2>&1 | tee -a "$LOG"

say "tokenizer"
$PY tokenizer/train_tok.py 2>&1 | tee -a "$LOG"
say "pack"
$PY data/scripts/pack_v2.py 2>&1 | tee -a "$LOG"

say "train 100M ($CONFIG)"
$PY train/train.py --config "$CONFIG" --max-minutes 900 2>&1 | tee -a "$LOG"

say "eval"
CKPT=checkpoints/model_v2_cloud/best.pt
[ -f "$CKPT" ] || CKPT=checkpoints/model_v2/best.pt
$PY eval/mc_probe.py --ckpt "$CKPT" --tag v2 2>&1 | tee -a "$LOG"
$PY eval/abstention.py --ckpt "$CKPT" --tag v2 2>&1 | tee -a "$LOG"
$PY eval/evaluate.py --ckpt "$CKPT" --tag v2 --data-dir data/tokenized_v2 2>&1 | tee -a "$LOG"

if [ -n "${HF_TOKEN:-}" ]; then
  say "upload dataset to HuggingFace"
  $PY scripts/upload_hf.py --repo "${HF_REPO:-hellorobot/zh-common-sense-corpus}" 2>&1 | tee -a "$LOG"
else
  say "HF_TOKEN not set, skip upload"
fi

say "CLOUD_RUN_DONE"
