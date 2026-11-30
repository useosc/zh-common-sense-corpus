#!/usr/bin/env bash
# After v3 pretraining: mid-training on the prebuilt corpus, then SFT.
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
git fetch -q origin && git reset --hard -q origin/main
set -a; . /root/autodl-tmp/.env; set +a
PY=/root/miniconda3/envs/cs/bin/python
mkdir -p logs checkpoints/sft_v3

while pgrep -f "train/train_weighted.py" >/dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] v3 pretraining finished"

if [ ! -f data/tokenized_mid/meta.json ]; then
  echo "[$(date +%H:%M:%S)] build mid corpus (fallback)"
  $PY data/scripts/build_mid.py 2>&1 | tail -6
  $PY data/scripts/pack_v2.py --dir data/mid --out data/tokenized_mid 2>&1 | tail -8
fi
cat data/tokenized_mid/meta.json

echo "[$(date +%H:%M:%S)] mid-training"
$PY train/train.py --config configs/v3_mid.toml --max-minutes 120 2>&1 | tail -20

echo "[$(date +%H:%M:%S)] SFT"
$PY sft/train_sft.py --ckpt checkpoints/model_v3_mid/best.pt --epochs 2 --bs 8 --accum 4 \
    --lr 2e-5 --max-minutes 240 2>&1 | tail -20
$PY sft/samples.py checkpoints/sft_v3/best.pt

echo POST_V3_DONE
