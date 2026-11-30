#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
/root/miniconda3/envs/cs/bin/python - <<'PY'
import json, zipfile
p="data/sft_raw/firefly.jsonl"
with open(p, encoding="utf-8") as f:
    for i,line in enumerate(f):
        j=json.loads(line)
        if i==0: print("SAMPLE", json.dumps(j, ensure_ascii=False)[:500])
        if i>=2: break
import collections, re
CJK=re.compile(r"[\u4e00-\u9fff]")
def zr(t): return len(CJK.findall(t))/max(len(t),1)
stats=collections.Counter(); n=0
for line in open(p, encoding="utf-8"):
    j=json.loads(line); conv=j.get("conversations",[])
    if not conv: stats["no_conv"]+=1; n+=1; continue
    roles=[c.get("from") for c in conv]
    vals=[str(c.get("value") or "") for c in conv]
    total=sum(len(v) for v in vals)
    if roles[0] not in ("human","user"): stats["bad_start"]+=1
    elif roles[-1] not in ("gpt","assistant"): stats["bad_end"]+=1
    elif total>4000: stats["too_long_total"]+=1
    elif any(len(v)>2000 for r,v in zip(roles,vals) if r in ("gpt","assistant")): stats["long_resp"]+=1
    elif any("```" in v for v in vals): stats["code"]+=1
    elif any(zr(v)<0.5 for v in vals): stats["lang"]+=1
    else: stats["ok"]+=1
    n+=1
    if n>=30000: break
print(stats, "n", n)

z="data/sft_raw/sharegpt90k.zip"
with zipfile.ZipFile(z) as zf:
    names=zf.namelist()
    print("zip names", names[:8], "count", len(names))
PY
