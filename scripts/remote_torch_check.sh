#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
tail -3 logs/torch_install.log
PY=/root/miniconda3/envs/cs/bin/python
$PY -c "import torch; print('torch', torch.__version__, torch.cuda.is_available())" 2>&1 | tail -2
