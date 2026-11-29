#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
/root/miniconda3/envs/cs/bin/python - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
print(api.whoami()["name"])
print(api.list_datasets(author="useosc", limit=5))
PY
