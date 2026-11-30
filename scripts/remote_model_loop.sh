#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
nohup bash scripts/remote_upload_model_v3b.sh > logs/nohup_upload_model_v3.log 2>&1 &
echo "model upload loop started $!"
