#!/usr/bin/env bash
cd /root/autodl-tmp
PY=/root/miniconda3/envs/cs/bin/python
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
$PY -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn \
  torch==2.5.1 "transformers>=4.51.0" accelerate 2>&1 | tail -3
$PY -c "import torch, transformers; print('torch', torch.__version__, torch.cuda.is_available(), 'tf', transformers.__version__)"
HF_ENDPOINT=https://hf-mirror.com $PY - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen3-Reranker-0.6B", local_dir="/root/autodl-tmp/qwen3rr",
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
print("model", p)
PY
