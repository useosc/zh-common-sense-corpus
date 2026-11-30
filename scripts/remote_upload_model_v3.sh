#!/usr/bin/env bash
# Upload v3 base model (and SFT model if present) to HuggingFace.
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
$PY - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])

def upload(repo, ckpt, card, title):
    api.create_repo(repo, repo_type="model", exist_ok=True)
    for local, remote in [(ckpt, "pytorch_model.pt"),
                          ("tokenizer/artifacts/tokenizer.json", "tokenizer.json")]:
        if os.path.exists(local):
            print("upload", local, "->", repo, flush=True)
            api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=repo, repo_type="model")
    open("/tmp/card.md", "w").write(card)
    api.upload_file(path_or_fileobj="/tmp/card.md", path_in_repo="README.md", repo_id=repo, repo_type="model")
    print("OK", repo, flush=True)

upload("hellorobot/zh-common-sense-236m-v3", "checkpoints/model_v3/best.pt",
       "# zh-common-sense-236m-v3\n\n236M 中文模型，v3 唯一化语料（约 50 亿 tokens）训练 9.8 亿 tokens，层级加权采样。\n", "v3")
if os.path.exists("checkpoints/sft_v3/best.pt"):
    upload("hellorobot/zh-common-sense-236m-v3-sft", "checkpoints/sft_v3/best.pt",
           "# zh-common-sense-236m-v3-sft\n\n在 zh-common-sense-236m-v3 上做 mid-training + SFT 后的对话模型。\n", "sft")
print("MODEL_UPLOAD_DONE")
PY
