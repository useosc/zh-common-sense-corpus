#!/usr/bin/env bash
cd /root/autodl-tmp
PY=/root/miniconda3/envs/cs/bin/python
$PY - <<'PY'
from modelscope.hub.api import HubApi
api = HubApi()
files = api.get_dataset_files('AI-ModelScope/SkyPile-150B', revision='master', root_path='data', recursive=True)
print('count', len(files))
for f in files[:15]:
    print(f.get('Path'), f.get('Size'))
PY
