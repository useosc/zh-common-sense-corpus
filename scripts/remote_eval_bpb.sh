#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
$PY data/scripts/make_eval_dir.py
$PY eval/evaluate.py --ckpt checkpoints/model_v3/best.pt --tag v3 --data-dir data/tokenized_v3_eval 2>&1 | tail -6
