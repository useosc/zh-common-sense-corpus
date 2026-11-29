#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
# pip must NOT go through the academic proxy
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export PIP_INDEX_URL=http://mirrors.aliyun.com/pypi/simple
export PIP_TRUSTED_HOST=mirrors.aliyun.com
PY=/root/miniconda3/envs/cs/bin/python
$PY -V
$PY -m pip install -q -r requirements.txt 2>&1 | tail -3
$PY -m pip install -q torch==2.5.1 2>&1 | tail -3
$PY -c "import torch, pyarrow, sklearn, tokenizers, huggingface_hub, requests; print('TORCH', torch.__version__, torch.cuda.is_available())"
echo SETUP_OK
