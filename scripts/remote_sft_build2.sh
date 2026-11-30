#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
git fetch -q origin && git reset --hard -q origin/main
/root/miniconda3/envs/cs/bin/python data/scripts/synth_unknown.py 2>&1 | tail -3
(
  /root/miniconda3/envs/cs/bin/python data/scripts/build_sft.py
  /root/miniconda3/envs/cs/bin/python data/scripts/inspect_sft.py
) > logs/nohup_sft_build2.log 2>&1 &
echo "rebuild started $!"
