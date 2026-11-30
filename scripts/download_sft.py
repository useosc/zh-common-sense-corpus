"""Download Chinese SFT sources to data/sft_raw/ (cloud side, direct HF)."""
from __future__ import annotations

import os
import time

import requests

OUT = "data/sft_raw"
LOG = "logs/sft_download.log"
URLS = {
    "firefly.jsonl": "https://huggingface.co/datasets/YeungNLP/firefly-train-1.1M/resolve/main/firefly-train-1.1M.jsonl",
    "cqia.jsonl": "https://huggingface.co/datasets/m-a-p/COIG-CQIA/resolve/main/COIG-CQIA-full.jsonl",
    "sharegpt_gpt4.jsonl": "https://huggingface.co/datasets/shibing624/sharegpt_gpt4/resolve/main/sharegpt_gpt4.jsonl",
    "sharegpt90k.zip": "https://huggingface.co/datasets/shareAI/ShareGPT-Chinese-English-90k/resolve/main/shareGPT/big_chat_79k.zip",
}


def say(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, url in URLS.items():
        path = os.path.join(OUT, name)
        if os.path.exists(path) and os.path.getsize(path) > 1e6:
            say(f"skip {name}")
            continue
        t0 = time.time()
        with requests.get(url, stream=True, timeout=(20, 180),
                          headers={"User-Agent": "Mozilla/5.0"}) as r:
            r.raise_for_status()
            with open(path + ".part", "wb") as f:
                for chunk in r.iter_content(8 * 1024 * 1024):
                    f.write(chunk)
        os.replace(path + ".part", path)
        say(f"{name} {os.path.getsize(path)/1e6:.0f}MB {os.path.getsize(path)/(time.time()-t0)/1e6:.1f}MB/s")
    say("SFT_DOWNLOAD_DONE")


if __name__ == "__main__":
    main()
