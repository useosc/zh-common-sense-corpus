#!/usr/bin/env bash
# Upload v3 unique dataset + 236M model to HuggingFace (run after training).
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
$PY - <<'PY'
import glob, os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])

ds = "hellorobot/zh-common-sense-corpus-v3"
api.create_repo(ds, repo_type="dataset", exist_ok=True)
for path in sorted(glob.glob("data/processed/unique/train-*.parquet")) + \
            sorted(glob.glob("data/processed/unique/val-*.parquet")) + ["data/processed/unique/stats.json"]:
    print("upload", path, flush=True)
    api.upload_file(path_or_fileobj=path, path_in_repo=os.path.basename(path), repo_id=ds, repo_type="dataset")
api.upload_file(path_or_fileobj="docs/HF_DATASET_CARD_V3.md", path_in_repo="README.md", repo_id=ds, repo_type="dataset")
print("DATASET_V3_OK")

model = "hellorobot/zh-common-sense-236m-v3"
api.create_repo(model, repo_type="model", exist_ok=True)
card = """# zh-common-sense-236m-v3

236M 参数中文模型（236.4M）：d=1024 / 18 层 / 16 头 / KV 4 / FFN 2816。
在唯一化 v3 语料上训练 30k 步 × 32,768 tokens ≈ 9.8 亿 tokens，按层级加权采样。

- 数据集：hellorobot/zh-common-sense-corpus-v3
- 训练：AutoDL 4080S-32G，30,200 tokens/s，约 9 小时
"""
for local, remote in [("checkpoints/model_v3/best.pt", "pytorch_model.pt"),
                      ("tokenizer/artifacts/tokenizer.json", "tokenizer.json")]:
    if os.path.exists(local):
        print("upload", local, flush=True)
        api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=model, repo_type="model")
open("/root/autodl-tmp/MODEL_CARD_V3.md", "w").write(card)
api.upload_file(path_or_fileobj="/root/autodl-tmp/MODEL_CARD_V3.md", path_in_repo="README.md", repo_id=model, repo_type="model")
print("MODEL_V3_OK")
PY
