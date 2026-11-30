#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
/root/miniconda3/envs/cs/bin/python - <<'PY'
from huggingface_hub import HfApi
import huggingface_hub
print(huggingface_hub.__version__, hasattr(HfApi, "upload_large_folder"))
PY
