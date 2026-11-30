#!/usr/bin/env bash
# Upload the unique v3 dataset to HuggingFace (can run during training).
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
(
  $PY - <<'PY'
import glob, os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
ds = "hellorobot/zh-common-sense-corpus-v3"
api.create_repo(ds, repo_type="dataset", exist_ok=True)
files = sorted(glob.glob("data/processed/unique/train-*.parquet")) + \
        sorted(glob.glob("data/processed/unique/val-*.parquet")) + ["data/processed/unique/stats.json"]
for path in files:
    print("upload", path, flush=True)
    api.upload_file(path_or_fileobj=path, path_in_repo=os.path.basename(path), repo_id=ds, repo_type="dataset")
api.upload_file(path_or_fileobj="docs/HF_DATASET_CARD_V3.md", path_in_repo="README.md", repo_id=ds, repo_type="dataset")
print("DATASET_V3_OK")
PY
) > logs/nohup_upload_ds_v3.log 2>&1 &
echo "dataset upload started $!"
