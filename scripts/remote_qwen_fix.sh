#!/usr/bin/env bash
cd /root/autodl-tmp
PY=/root/miniconda3/envs/cs/bin/python
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
$PY -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn "transformers==4.51.3" 2>&1 | tail -2
$PY -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
nohup bash /root/autodl-tmp/run_qwen_all.sh > /root/autodl-tmp/qwen_all.log 2>&1 &
echo restarted $!
