#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
mkdir -p data/hf_upload_v4
cp -f tokenizer/v4/tokenizer.json data/hf_upload_v4/tokenizer_v4.json
cp -f tokenizer/artifacts/tokenizer.json data/hf_upload_v4/tokenizer_artifacts.json
cp -f data/processed/v4/meta.json data/hf_upload_v4/v4_meta.json
$PY - <<'PY'
import json, hashlib, os
meta = json.load(open('data/processed/v4/meta.json'))
meta['train_bin_bytes'] = os.path.getsize('data/processed/v4/train.bin')
meta['val_bin_bytes'] = os.path.getsize('data/processed/v4/val.bin')
json.dump(meta, open('data/hf_upload_v4/v4_meta.json','w'), ensure_ascii=False, indent=2)
print(json.dumps(meta, indent=2))
PY
$PY scripts/upload_dataset_resumable.py --repo hellorobot/zh-common-sense-logs --dir data/hf_upload_v4 2>&1 | tail -3
