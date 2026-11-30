#!/usr/bin/env bash
# Recover after tokenizer mismatch: re-eval v3, repack mid, rerun mid + SFT.
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
set -a; . /root/autodl-tmp/.env; set +a
PY=/root/miniconda3/envs/cs/bin/python
pkill -f "train/train.py --config configs/v3_mid.toml" 2>/dev/null || true
sleep 2

echo "[$(date +%H:%M:%S)] eval v3 with recovered tokenizer"
$PY data/scripts/make_eval_dir.py
$PY eval/mc_probe.py --ckpt checkpoints/model_v3/best.pt --tag v3 2>&1 | tail -4
$PY eval/abstention.py --ckpt checkpoints/model_v3/best.pt --tag v3 2>&1 | tail -6
$PY eval/evaluate.py --ckpt checkpoints/model_v3/best.pt --tag v3 --data-dir data/tokenized_v3_eval 2>&1 | tail -6

echo "[$(date +%H:%M:%S)] repack mid"
$PY data/scripts/pack_v2.py --dir data/mid --out data/tokenized_mid 2>&1 | tail -8

echo "[$(date +%H:%M:%S)] start mid + sft chain"
nohup bash scripts/remote_mid_sft.sh > logs/nohup_mid_sft.log 2>&1 &
echo "chain pid $!"
