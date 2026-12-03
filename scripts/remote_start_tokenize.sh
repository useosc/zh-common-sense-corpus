#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
mkdir -p tokenizer/v4
cp -f tokenizer/artifacts/tokenizer.json tokenizer/v4/tokenizer.json
PY=/root/miniconda3/envs/cs/bin/python
nohup $PY data/scripts/tokenize_parts.py --parts data/processed/full --out data/processed/v4 --workers 12 --val-pct 1 > logs/tokenize.log 2>&1 &
echo "tokenize started $!"
sleep 20
tail -3 logs/tokenize.log
