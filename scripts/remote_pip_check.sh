#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
ps aux | grep -c "[p]ip install"
tail -c 400 /root/autodl-tmp/zh-common-sense-corpus/logs/torch_install.log
du -sh /root/.cache/pip 2>/dev/null
/root/miniconda3/envs/cs/bin/python -m pip show torch 2>/dev/null | head -3
