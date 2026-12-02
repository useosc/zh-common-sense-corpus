#!/usr/bin/env bash
set -uo pipefail
cd /root/autodl-tmp
if [ ! -d zh-common-sense-corpus/.git ]; then
  source /etc/network_turbo >/dev/null 2>&1 || true
  git clone --depth 1 https://github.com/useosc/zh-common-sense-corpus.git
fi
cd zh-common-sense-corpus
git fetch -q origin && git reset --hard -q origin/main
PY=/root/miniconda3/envs/cs/bin/python
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
if [ ! -x "$PY" ]; then
  /root/miniconda3/bin/conda create -y -q -n cs python=3.11 >/dev/null 2>&1
fi
$PY -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn \
  pyarrow scikit-learn scipy numpy requests huggingface_hub tokenizers 2>&1 | tail -3
$PY -c "import pyarrow, sklearn, tokenizers, huggingface_hub; print('env ok')"
mkdir -p classifier data/sources/wave data/processed/full logs
