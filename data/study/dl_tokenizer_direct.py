import os

import requests

BASE = "https://hf-mirror.com/datasets/hellorobot/zh-common-sense-corpus-v4-tokens/resolve/main"
files = {"tokenizer_v4.json": "tokenizer/v4/tokenizer.json",
         "meta.json": "data/processed/v4/meta.json"}
os.makedirs("data/processed/v4", exist_ok=True)
for src, dst in files.items():
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    r = requests.get(f"{BASE}/{src}", stream=True, timeout=60,
                     headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    with open(dst, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    print(dst, os.path.getsize(dst))

import hashlib, json, shutil
shutil.copyfile("tokenizer/v4/tokenizer.json", "tokenizer/artifacts/tokenizer.json")
sha = hashlib.sha256(open("tokenizer/artifacts/tokenizer.json", "rb").read()).hexdigest()
meta = json.load(open("data/processed/v4/meta.json"))
print("sha", sha[:16], "want", meta["tokenizer_sha256"][:16], "match", sha == meta["tokenizer_sha256"])
