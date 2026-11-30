#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
/root/miniconda3/envs/cs/bin/python - <<'PY'
import json, collections
p="data/sft_raw/sharegpt_gpt4.jsonl"
n=0; st=collections.Counter()
for line in open(p, encoding="utf-8"):
    j=json.loads(line)
    if n<1: print(json.dumps(j, ensure_ascii=False)[:400])
    conv=j.get("conversations") or []
    if len(conv)<2: st["short"]+=1
    else:
        roles=[c.get("from") for c in conv]
        vals=[str(c.get("value") or "") for c in conv]
        st["first_"+str(roles[0])]+=1
        st["any_code"]+= ("```" in "".join(vals))
        st["len_gt4k"]+= (sum(len(v) for v in vals)>4000)
    n+=1
    if n>=3000: break
print(st)
PY
