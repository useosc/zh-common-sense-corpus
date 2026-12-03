import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import snapshot_download

targets = [
    ("opendatalab/K12textbook", "data/textbooks/k12", ["*.json", "*.jsonl", "*.parquet", "*.md", "*.txt"]),
    ("SmallDoge/MiniCorpus", "data/textbooks/minicorpus", ["textbook-zh/*"]),
]
for repo, out, pats in targets:
    p = snapshot_download(repo, repo_type="dataset", local_dir=out, allow_patterns=pats)
    print(repo, "->", p, flush=True)
