#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export PIP_INDEX_URL=http://mirrors.aliyun.com/pypi/simple
export PIP_TRUSTED_HOST=mirrors.aliyun.com
PY=/root/miniconda3/envs/cs/bin/python
$PY -m pip install -q -U huggingface_hub 2>&1 | tail -2
$PY -c "import huggingface_hub as h; print(h.__version__)"
