#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
echo "== setup.log tail =="
tail -15 logs/setup.log
echo "== start torch install (background) =="
PY=/root/miniconda3/envs/cs/bin/python
nohup $PY -m pip install --no-cache-dir torch==2.4.1 > logs/torch_install.log 2>&1 &
echo started
