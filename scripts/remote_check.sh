#!/usr/bin/env bash
set -x
source /etc/network_turbo >/dev/null 2>&1 || true
PY=/root/miniconda3/envs/cs/bin/python
$PY -V
$PY -c "import torch, pyarrow, sklearn, tokenizers, huggingface_hub; print('torch', torch.__version__, torch.cuda.is_available())"
cd /root/autodl-tmp/zh-common-sense-corpus
df -h / | tail -1
ls
