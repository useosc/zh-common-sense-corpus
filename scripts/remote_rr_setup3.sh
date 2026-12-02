#!/usr/bin/env bash
cd /root/autodl-tmp
PY=/root/miniconda3/bin/python
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
$PY -m pip install -q -i https://pypi.org/simple --trusted-host pypi.org --trusted-host files.pythonhosted.org \
  "transformers==4.38.2" sentencepiece scikit-learn scipy pyarrow 2>&1 | tail -4
source /etc/network_turbo >/dev/null 2>&1 || true
$PY -c "import transformers; print('tf', transformers.__version__)"
$PY - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("BAAI/bge-reranker-base", local_dir="/root/autodl-tmp/bge-rr",
                      allow_patterns=["*.json", "*.bin", "*.model", "*.txt"])
print("model", p)
PY
