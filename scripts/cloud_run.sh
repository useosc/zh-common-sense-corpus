#!/usr/bin/env bash
# One-shot cloud pipeline for AutoDL (or any Linux GPU box).
#
#   export HF_TOKEN=hf_xxx
#   bash scripts/cloud_run.sh /root/autodl-tmp/zh-common-sense-corpus
#
# What it does: download SkyPile shards -> filter -> synth -> build corpus ->
# tokenizer -> pack -> train 100M -> eval -> upload parquet + data card to HF.
# Every stage is idempotent and skips work whose output already exists.
set -uo pipefail

REPO=${1:-$(pwd)}
cd "$REPO"
LOG=logs/cloud_run.log
mkdir -p logs
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

# AutoDL academic acceleration makes huggingface.co / github.com reachable.
if [ -f /etc/network_turbo ]; then
  # shellcheck disable=SC1091
  source /etc/network_turbo || true
  say "network_turbo enabled"
fi
export HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co}
export PYTHONIOENCODING=utf-8

python -m pip install -q -r requirements.txt || say "pip install failed (continuing)"

if [ ! -f data/sources/filelist.txt ]; then
  say "fetching SkyPile file list"
  python - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(endpoint=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
files = [f for f in api.list_repo_files("Skywork/SkyPile-150B", repo_type="dataset") if f.endswith(".jsonl")]
os.makedirs("data/sources", exist_ok=True)
open("data/sources/filelist.txt", "w").write("\n".join(files))
print("files:", len(files))
PY
fi

say "download shards"
python scripts/download_parallel.py 2>&1 | tee -a "$LOG"

say "synthetic slices"
python data/scripts/synth.py 2>&1 | tee -a "$LOG"
python data/scripts/synth_unknown.py 2>&1 | tee -a "$LOG"

if [ ! -f data/processed/web_common.parquet ]; then
  say "filter web corpus (10 workers, delete raw)"
  python data/scripts/filter_web_v2.py --workers 10 --delete-raw 2>&1 | tee -a "$LOG"
fi

say "build corpus"
python data/scripts/build_corpus_v2.py 2>&1 | tee -a "$LOG"

say "tokenizer"
python tokenizer/train_tok.py 2>&1 | tee -a "$LOG"

say "pack"
python data/scripts/pack_v2.py 2>&1 | tee -a "$LOG"

say "train 100M"
python train/train.py --config configs/v2_100m.toml --max-minutes 900 2>&1 | tee -a "$LOG"

say "eval"
python eval/mc_probe.py --ckpt checkpoints/model_v2/best.pt --tag v2 2>&1 | tee -a "$LOG"
python eval/abstention.py --ckpt checkpoints/model_v2/best.pt --tag v2 2>&1 | tee -a "$LOG"
python eval/evaluate.py --ckpt checkpoints/model_v2/best.pt --tag v2 --data-dir data/tokenized_v2 2>&1 | tee -a "$LOG"

if [ -n "${HF_TOKEN:-}" ]; then
  say "upload dataset to HuggingFace"
  python scripts/upload_hf.py --repo "${HF_REPO:-useosc/zh-common-sense-corpus}" 2>&1 | tee -a "$LOG"
else
  say "HF_TOKEN not set, skip upload"
fi

say "CLOUD_RUN_DONE"
