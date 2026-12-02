"""Build the full-corpus manifest: SkyPile + FineWeb-2 + Wikipedia."""
import json
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import HfApi

api = HfApi(endpoint="https://hf-mirror.com")
sky = sorted(f for f in api.list_repo_files("Skywork/SkyPile-150B", repo_type="dataset") if f.endswith(".jsonl"))
fw = sorted(f for f in api.list_repo_files("HuggingFaceFW/fineweb-2", repo_type="dataset")
            if f.startswith("data/cmn_Hani/train/"))
wiki = sorted(f for f in api.list_repo_files("wikimedia/wikipedia", repo_type="dataset")
              if f.startswith("20231101.zh/"))
step = max(1, len(fw) // 40)
fw = fw[::step][:40]

entries = []
for f in sky:
    entries.append({"url": f"https://huggingface.co/datasets/Skywork/SkyPile-150B/resolve/main/{f}",
                    "name": f"skypile__{os.path.basename(f)}", "source": "skypile"})
for f in fw:
    entries.append({"url": f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/main/{f}",
                    "name": f"fineweb2__{os.path.basename(f)}", "source": "fineweb2"})
for f in wiki:
    entries.append({"url": f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/{f}",
                    "name": f"wikipedia__{os.path.basename(f)}", "source": "wikipedia"})

json.dump(entries, open("data/sources/full_manifest.json", "w"), ensure_ascii=False, indent=1)
print("entries", len(entries), "sources", {k: sum(1 for e in entries if e["source"] == k)
                                           for k in ("skypile", "fineweb2", "wikipedia")})
