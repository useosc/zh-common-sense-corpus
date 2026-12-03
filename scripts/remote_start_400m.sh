#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
# wait for tokenization to finish so we don't steal CPU
for i in $(seq 1 120); do
  if [ -f data/processed/v4/meta.json ] && [ -f data/processed/v4/train.bin ]; then
    break
  fi
  sleep 60
done
cat data/processed/v4/meta.json
PY=/root/miniconda3/envs/cs/bin/python
nohup $PY train/train.py --config configs/v4_400m.toml > logs/train_v4_400m.log 2>&1 &
echo "train started $!"
sleep 30
tail -5 logs/train_v4_400m.log
