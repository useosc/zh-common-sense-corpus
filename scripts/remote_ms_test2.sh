#!/usr/bin/env bash
cd /root/autodl-tmp
PY=/root/miniconda3/envs/cs/bin/python
rm -rf /root/autodl-tmp/mstest
time $PY - <<'PY'
from modelscope import dataset_snapshot_download
p = dataset_snapshot_download('AI-ModelScope/SkyPile-150B',
                              allow_file_pattern='data/2020-40_zh_head_0002.jsonl',
                              local_dir='/root/autodl-tmp/mstest')
print('ok', p)
PY
du -sh /root/autodl-tmp/mstest
