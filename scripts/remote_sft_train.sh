#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
git fetch -q origin && git reset --hard -q origin/main
set -a; . /root/autodl-tmp/.env; set +a
mkdir -p logs checkpoints/sft_v3
(
  while pgrep -f "train/train_weighted.py" >/dev/null; do sleep 60; done
  echo "[$(date +%H:%M:%S)] v3 training finished, start SFT"
  /root/miniconda3/envs/cs/bin/python sft/train_sft.py --ckpt checkpoints/model_v3/best.pt \
      --epochs 2 --bs 8 --accum 4 --lr 2e-5 --max-minutes 240
  /root/miniconda3/envs/cs/bin/python sft/samples.py checkpoints/sft_v3/best.pt
  echo SFT_DONE
) > logs/nohup_sft_train.log 2>&1 &
echo "sft waiter started $!"
