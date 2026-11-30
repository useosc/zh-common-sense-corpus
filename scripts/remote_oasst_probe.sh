#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp/zh-common-sense-corpus
curl -sL --max-time 120 -o data/sft_raw/oasst_trees.jsonl.gz "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.trees.jsonl.gz"
ls -lh data/sft_raw/oasst_trees.jsonl.gz
/root/miniconda3/envs/cs/bin/python - <<'PY'
import gzip, json
n=0
with gzip.open("data/sft_raw/oasst_trees.jsonl.gz","rt",encoding="utf-8") as f:
    for line in f:
        t=json.loads(line)
        print(list(t)[:12])
        print(json.dumps(t, ensure_ascii=False)[:500])
        n+=1
        if n>=1: break
PY
