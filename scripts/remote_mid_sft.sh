#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
set -a; . /root/autodl-tmp/.env; set +a
PY=/root/miniconda3/envs/cs/bin/python
echo "[$(date +%H:%M:%S)] mid-training"
$PY train/train.py --config configs/v3_mid.toml --max-minutes 120 2>&1 | tail -25
echo "[$(date +%H:%M:%S)] SFT"
$PY sft/train_sft.py --ckpt checkpoints/model_v3_mid/best.pt --epochs 2 --bs 8 --accum 4 \
    --lr 2e-5 --max-minutes 240 2>&1 | tail -25
$PY sft/samples.py checkpoints/sft_v3/best.pt
echo MID_SFT_DONE
