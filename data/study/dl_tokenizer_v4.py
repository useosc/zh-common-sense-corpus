import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import hf_hub_download

files = [("tokenizer_v4.json", "tokenizer/v4/tokenizer.json"),
         ("meta.json", "data/processed/v4/meta_ref.json")]
for src, dst in files:
    p = hf_hub_download("hellorobot/zh-common-sense-corpus-v4-tokens", src,
                        repo_type="dataset", local_dir="data/processed/_dl_tokens")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.replace(p, dst)
    print(dst, os.path.getsize(dst))
import shutil
shutil.copyfile("tokenizer/v4/tokenizer.json", "tokenizer/artifacts/tokenizer.json")

import hashlib, json
sha = hashlib.sha256(open("tokenizer/artifacts/tokenizer.json", "rb").read()).hexdigest()
meta = json.load(open("data/processed/v4/meta_ref.json"))
print("sha", sha[:16], "meta wants", meta["tokenizer_sha256"][:16], "match", sha == meta["tokenizer_sha256"])
