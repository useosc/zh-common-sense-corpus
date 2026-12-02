import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import hf_hub_download

files = [
    ("HuggingFaceFW/fineweb-2", "data/cmn_Hani/train/000_00000.parquet", "data/study/fineweb2_shard.parquet"),
    ("wikimedia/wikipedia", "20231101.zh/train-00000-of-00006.parquet", "data/study/wiki_zh_shard.parquet"),
]
for repo, f, out in files:
    if os.path.exists(out) and os.path.getsize(out) > 1e8:
        print("skip", out, os.path.getsize(out))
        continue
    p = hf_hub_download(repo_id=repo, filename=f, repo_type="dataset", local_dir="data/study/_dl")
    os.replace(p, out)
    print(out, os.path.getsize(out))
