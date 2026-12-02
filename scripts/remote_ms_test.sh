#!/usr/bin/env bash
cd /root/autodl-tmp
PY=/root/miniconda3/envs/cs/bin/python
$PY -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn modelscope 2>&1 | tail -2
rm -rf /root/autodl-tmp/mstest
time $PY - <<'PY'
from modelscope.hub.snapshot_download import snapshot_download
p = snapshot_download('AI-ModelScope/SkyPile-150B',
                      allow_file_pattern='data/2020-40_zh_head_0002.jsonl',
                      local_dir='/root/autodl-tmp/mstest')
print('ok', p)
PY
du -sh /root/autodl-tmp/mstest
