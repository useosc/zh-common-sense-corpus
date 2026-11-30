#!/usr/bin/env bash
# Archive checkpoints of a running job that only writes last.pt.
# Every 5 min: copy last.pt to archive/step_<step>.pt, keep the newest 3.
cd /root/autodl-tmp/zh-common-sense-corpus
CKPT=checkpoints/model_v3_mid
while true; do
  if [ -f "$CKPT/metrics.jsonl" ] && [ -f "$CKPT/last.pt" ]; then
    STEP=$(grep -o '"step": [0-9]*' "$CKPT/metrics.jsonl" | tail -1 | grep -o '[0-9]*')
    if [ -n "$STEP" ] && [ ! -f "$CKPT/archive/step_$(printf %06d "$STEP").pt" ]; then
      mkdir -p "$CKPT/archive"
      cp "$CKPT/last.pt" "$CKPT/archive/step_$(printf %06d "$STEP").pt"
      ls -1t "$CKPT/archive"/step_*.pt 2>/dev/null | tail -n +4 | xargs -r rm -f
      echo "[$(date +%H:%M:%S)] archived step $STEP"
    fi
  fi
  sleep 300
done
