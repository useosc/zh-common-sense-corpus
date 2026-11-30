#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
set -a; . /root/autodl-tmp/.env; set +a
pkill -TERM -f "sft/train_[s]ft.py" 2>/dev/null || true
sleep 5
nohup bash -c '
  /root/miniconda3/envs/cs/bin/python sft/train_sft.py --ckpt checkpoints/model_v3_mid/best.pt \
      --epochs 2 --bs 8 --accum 4 --lr 2e-5 --max-minutes 240 --save-interval 1000 --resume
  echo SFT_EXIT $?
  /root/miniconda3/envs/cs/bin/python sft/samples.py checkpoints/sft_v3/best.pt
' > logs/nohup_sft_run3.log 2>&1 &
echo "sft resumed $!"
sleep 20
tail -3 logs/nohup_sft_run3.log
