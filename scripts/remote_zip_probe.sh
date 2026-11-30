#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
/root/miniconda3/envs/cs/bin/python - <<'PY'
import json, zipfile
z="data/sft_raw/sharegpt90k.zip"
with zipfile.ZipFile(z) as zf:
    names=[n for n in zf.namelist() if n.endswith(".json")][:2]
    for n in names:
        d=json.loads(zf.read(n))
        print(n, type(d), list(d)[:6] if isinstance(d,dict) else len(d))
        print(json.dumps(d, ensure_ascii=False)[:400])
PY
