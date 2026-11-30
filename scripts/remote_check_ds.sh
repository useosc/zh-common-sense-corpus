#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
/root/miniconda3/envs/cs/bin/python - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
fs = api.list_repo_files("hellorobot/zh-common-sense-corpus-v3", repo_type="dataset")
print(len(fs), "README.md" in fs, sorted(fs)[:3], sorted(fs)[-3:])
info = api.dataset_info("hellorobot/zh-common-sense-corpus-v3")
print("cardData", bool(info.cardData), info.sha[:8])
PY
