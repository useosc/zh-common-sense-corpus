"""Build a download manifest locally (via hf-mirror API) and upload it to the box."""
import json
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import HfApi

api = HfApi(endpoint="https://hf-mirror.com")
sky = [f for f in api.list_repo_files("Skywork/SkyPile-150B", repo_type="dataset") if f.endswith(".jsonl")]
fw = sorted(f for f in api.list_repo_files("HuggingFaceFW/fineweb-2", repo_type="dataset")
            if f.startswith("data/cmn_Hani/train/"))
wiki = sorted(f for f in api.list_repo_files("wikimedia/wikipedia", repo_type="dataset")
              if f.startswith("20231101.zh/"))
step = max(1, len(sky) // 110)
sky = sky[::step][:110]
man = {
    "skypile": [f"https://huggingface.co/datasets/Skywork/SkyPile-150B/resolve/main/{f}" for f in sky],
    "fineweb2": [f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/main/{f}" for f in fw[:4]],
    "wikipedia": [f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/{f}" for f in wiki[:6]],
}
os.makedirs("data/sources", exist_ok=True)
json.dump(man, open("data/sources/manifest_v3.json", "w"), indent=1)
print({k: len(v) for k, v in man.items()})
