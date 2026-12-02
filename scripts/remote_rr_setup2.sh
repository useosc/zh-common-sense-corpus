#!/usr/bin/env bash
cd /root/autodl-tmp
PY=/root/miniconda3/bin/python
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
$PY -m pip install -q --upgrade pip 2>&1 | tail -2
$PY -m pip install "transformers==4.38.2" sentencepiece scikit-learn scipy pyarrow 2>&1 | tail -5
$PY -c "import transformers; print('OK', transformers.__version__)"
