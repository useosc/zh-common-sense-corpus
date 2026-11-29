#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; [ -f /root/autodl-tmp/.env ] && . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
cat > /root/autodl-tmp/MODEL_CARD.md <<'EOF'
# zh-common-sense-100m-v2

100.7M 参数中文常识小模型（Llama 风格：RMSNorm + SwiGLU + RoPE + GQA，12 层，
d=768，6.4 万 token/步，训练 7.9 亿 tokens）。

- 数据：hellorobot/zh-common-sense-corpus（SkyPile 过滤网页 + 合成常识 + 弃答切片）
- 训练：AutoDL 4090-48G，43k tokens/s，约 5 小时
- 验证集：loss 3.846 / ppl 46.8 / BPB 1.167
- 常识探针（85 题 4 选 1）：34.1%
- 弃答率：0%（训练数据中弃答切片占比过低，未学会"不知道"）

这是"数据验证版"，不是可用产品模型。
EOF
$PY - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
repo = "hellorobot/zh-common-sense-100m-v2"
api.create_repo(repo, repo_type="model", exist_ok=True, private=False)
for local, remote in [("checkpoints/model_v2_cloud/best.pt", "pytorch_model.pt"),
                      ("tokenizer/artifacts/tokenizer.json", "tokenizer.json"),
                      ("/root/autodl-tmp/MODEL_CARD.md", "README.md")]:
    print("upload", local, flush=True)
    api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=repo, repo_type="model")
print("MODEL_UPLOAD_OK")
PY
