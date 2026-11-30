#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
echo "== procs =="; pgrep -af "download_sft|build_sft" | head -3
echo "== raw =="; ls -lh data/sft_raw
echo "== sft =="; ls -lh data/sft 2>/dev/null | head
echo "== log =="; tail -5 logs/nohup_sft.log
