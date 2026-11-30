#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
$PY data/scripts/make_eval_dir.py >/dev/null
echo "== mid on v3 val =="
$PY eval/evaluate.py --ckpt checkpoints/model_v3_mid/best.pt --tag v3mid --data-dir data/tokenized_v3_eval 2>&1 | tail -4
echo "== mid mc probe =="
$PY eval/mc_probe.py --ckpt checkpoints/model_v3_mid/best.pt --tag v3mid 2>&1 | tail -4
echo "== mid abstention =="
$PY eval/abstention.py --ckpt checkpoints/model_v3_mid/best.pt --tag v3mid 2>&1 | tail -5
