#!/usr/bin/env bash
cd /root/autodl-tmp
PY=/root/miniconda3/bin/python
$PY -V
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
$PY -m pip --version
curl -s -o /dev/null -w "aliyun %{http_code}\n" --max-time 15 http://mirrors.aliyun.com/pypi/simple/
curl -s -o /dev/null -w "pypi %{http_code}\n" --max-time 15 https://pypi.org/simple/
$PY -m pip install -v "transformers==4.38.2" 2>&1 | tail -8
