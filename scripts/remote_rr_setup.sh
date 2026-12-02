#!/usr/bin/env bash
set -uo pipefail
cd /root/autodl-tmp
PY=/root/miniconda3/bin/python
$PY -V
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export PIP_INDEX_URL=http://mirrors.aliyun.com/pypi/simple
export PIP_TRUSTED_HOST=mirrors.aliyun.com
$PY -m pip install -q "transformers==4.38.2" sentencepiece scikit-learn scipy pyarrow 2>&1 | tail -3
source /etc/network_turbo >/dev/null 2>&1 || true
$PY - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("BAAI/bge-reranker-base", local_dir="/root/autodl-tmp/bge-rr",
                      allow_patterns=["*.json", "*.bin", "*.model", "*.txt"])
print("model", p)
PY
$PY -c "import transformers, torch; print('tf', transformers.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
