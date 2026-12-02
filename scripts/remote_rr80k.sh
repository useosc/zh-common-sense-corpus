#!/usr/bin/env bash
cd /root/autodl-tmp
cp -f zh-common-sense-corpus/data/study/reranker_train.py reranker80k.py
sed -i 's|/root/autodl-tmp/labels.jsonl|/root/autodl-tmp/labels80k.jsonl|; s|/root/autodl-tmp/reranker_eval.json|/root/autodl-tmp/reranker_eval_80k.json|' reranker80k.py
grep -n 'labels80k\|reranker_eval_80k' reranker80k.py | head -2
nohup /root/miniconda3/bin/python reranker80k.py > rr80k.log 2>&1 &
echo "rr80k started $!"
sleep 10
tail -3 rr80k.log
