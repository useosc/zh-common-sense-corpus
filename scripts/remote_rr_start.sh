#!/usr/bin/env bash
cd /root/autodl-tmp
PY=/root/miniconda3/bin/python
nohup $PY reranker_train.py > rr_train.log 2>&1 &
echo "started $!"
sleep 20
tail -5 rr_train.log
