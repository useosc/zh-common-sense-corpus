#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
PY=/root/miniconda3/envs/cs/bin/python
ps aux | grep -c "[p]ip install"
$PY -m pip show torch 2>/dev/null | grep -E "Version|Location"
tail -c 300 /root/autodl-tmp/zh-common-sense-corpus/logs/torch_install.log
