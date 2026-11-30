#!/usr/bin/env bash
# Continue pretraining v3 on a fresh AutoDL 4090: rebuild bins, then anneal.
set -uo pipefail
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
git fetch -q origin && git reset --hard -q origin/main
set -a; [ -f /root/autodl-tmp/.env ] && . /root/autodl-tmp/.env; set +a
PY=/root/miniconda3/envs/cs/bin/python
mkdir -p data/sources data/processed logs

echo "[$(date +%H:%M:%S)] download corpus v3 parquet"
$PY - <<'PY'
import os
from huggingface_hub import HfApi, hf_hub_download
api = HfApi(endpoint="https://hf-mirror.com", token=os.environ.get("HF_TOKEN"))
files = [f for f in api.list_repo_files("hellorobot/zh-common-sense-corpus-v3", repo_type="dataset") if f.endswith(".parquet")]
os.makedirs("data/processed/unique", exist_ok=True)
for f in files:
    hf_hub_download("hellorobot/zh-common-sense-corpus-v3", f, repo_type="dataset",
                    local_dir="data/processed/unique")
print("downloaded", len(files))
PY

echo "[$(date +%H:%M:%S)] tokenizer + init checkpoint"
$PY - <<'PY'
import os
from huggingface_hub import hf_hub_download
hf_hub_download("hellorobot/zh-common-sense-236m-v3", "tokenizer.json", repo_type="model", local_dir="tokenizer/artifacts")
hf_hub_download("hellorobot/zh-common-sense-236m-v3", "best.pt", repo_type="model", local_dir="checkpoints/v3_init")
PY
mv -f tokenizer/artifacts/tokenizer.json tokenizer/artifacts/tokenizer.json 2>/dev/null || true

echo "[$(date +%H:%M:%S)] pack by bucket"
$PY data/scripts/pack_by_bucket.py --dir data/processed/unique --out data/tokenized_v3

echo "[$(date +%H:%M:%S)] continue pretraining"
$PY train/train_weighted.py --config configs/v3_continue.toml \
    --init-from checkpoints/v3_init/best.pt --max-minutes 720 2>&1 | tail -30

echo "[$(date +%H:%M:%S)] eval"
CKPT=checkpoints/model_v3_cont/best.pt
[ -f "$CKPT" ] || CKPT=checkpoints/model_v3_cont/last.pt
$PY data/scripts/make_eval_dir.py >/dev/null
$PY eval/mc_probe.py --ckpt "$CKPT" --tag v3cont 2>&1 | tail -4
$PY eval/abstention.py --ckpt "$CKPT" --tag v3cont 2>&1 | tail -5
$PY eval/evaluate.py --ckpt "$CKPT" --tag v3cont --data-dir data/tokenized_v3_eval 2>&1 | tail -4
echo CONTINUE_DONE
