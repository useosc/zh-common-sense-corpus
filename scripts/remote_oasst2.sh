#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
/root/miniconda3/envs/cs/bin/python - <<'PY'
import gzip, json, collections
p="data/sft_raw/oasst_trees.jsonl.gz"
zh=0; total=0; langs=collections.Counter(); keys=set()
with gzip.open(p,"rt",encoding="utf-8") as f:
    for i,line in enumerate(f):
        t=json.loads(line); total+=1
        keys|=set(t)
        if i==0:
            print("TREE KEYS", list(t))
            print("PROMPT KEYS", list(t["prompt"]))
        pr=t["prompt"]; langs[pr.get("lang")]+=1
        if pr.get("lang","").startswith("zh"): zh+=1
        if total>=5000: break
print("total",total,"zh prompts",zh)
print(langs.most_common(10))
print("keys",keys)
PY
