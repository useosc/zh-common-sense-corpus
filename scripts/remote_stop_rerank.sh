#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f 'data/scripts/rerank_[p]arts.py' 2>/dev/null || true
sleep 2
echo "rerank stopped: $(pgrep -fc 'rerank_[p]arts.py' || true)"
echo "parts full: $(ls data/processed/full | wc -l)"
echo "parts reranked: $(ls data/processed/reranked 2>/dev/null | wc -l)"
