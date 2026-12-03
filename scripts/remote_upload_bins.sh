#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
$PY -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn hf_transfer 2>&1 | tail -1
mkdir -p data/token_shards
cd data/token_shards
rm -f train_*.bin val.bin meta.json tokenizer_v4.json README.md
split -b 2G -d ../processed/v4/train.bin train_
cp -f ../processed/v4/val.bin val.bin
cp -f ../processed/v4/meta.json meta.json
cp -f ../../tokenizer/v4/tokenizer.json tokenizer_v4.json
cp -f ../../data/hf_tokens/README.md README.md 2>/dev/null || true
ls -lh | head -5
cd /root/autodl-tmp/zh-common-sense-corpus
export HF_HUB_ENABLE_HF_TRANSFER=1
nohup $PY - > logs/upload_bins.log 2>&1 <<'PY' &
import glob, os, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from huggingface_hub import HfApi

api = HfApi(token=os.environ['HF_TOKEN'])
repo = 'hellorobot/zh-common-sense-corpus-v4-tokens'
api.create_repo(repo, repo_type='dataset', exist_ok=True)
files = sorted(glob.glob('data/token_shards/*'))
print('files', len(files), flush=True)
if os.path.exists('data/token_shards/README.md'):
    api.upload_file(path_or_fileobj='data/token_shards/README.md', path_in_repo='README.md',
                    repo_id=repo, repo_type='dataset')
t0 = time.time()
done = 0
def up(p):
    name = os.path.basename(p)
    api.upload_file(path_or_fileobj=p, path_in_repo=name, repo_id=repo, repo_type='dataset')
    return name, os.path.getsize(p)
with ThreadPoolExecutor(8) as ex:
    futs = [ex.submit(up, p) for p in files if not p.endswith('.md')]
    for f in as_completed(futs):
        name, size = f.result()
        done += size
        print(f'{name} {size/1e6:.0f}MB total {done/1e9:.1f}GB {done/1e6/(time.time()-t0):.1f}MB/s', flush=True)
print('UPLOAD_DONE', flush=True)
PY
echo "upload started $!"
