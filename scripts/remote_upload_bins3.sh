#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
set -a; . /root/autodl-tmp/.env; set +a
cd /root/autodl-tmp/zh-common-sense-corpus
PY=/root/miniconda3/envs/cs/bin/python
export HF_XET_HIGH_PERFORMANCE=1
nohup $PY - > logs/upload_bins.log 2>&1 <<'PY' &
import glob, os, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from huggingface_hub import HfApi

api = HfApi(token=os.environ['HF_TOKEN'])
repo = 'hellorobot/zh-common-sense-corpus-v4-tokens'
for i in range(10):
    try:
        api.create_repo(repo, repo_type='dataset', exist_ok=True)
        print('repo ok', flush=True)
        break
    except Exception as e:
        print('create retry', i, type(e).__name__, flush=True)
        time.sleep(15)
files = sorted(glob.glob('data/token_shards/*'))
print('files', len(files), flush=True)
if os.path.exists('data/token_shards/README.md'):
    for i in range(5):
        try:
            api.upload_file(path_or_fileobj='data/token_shards/README.md', path_in_repo='README.md',
                            repo_id=repo, repo_type='dataset')
            break
        except Exception:
            time.sleep(10)
t0 = time.time()
done = 0
lock = __import__('threading').Lock()

def up(p):
    name = os.path.basename(p)
    for attempt in range(5):
        try:
            api.upload_file(path_or_fileobj=p, path_in_repo=name, repo_id=repo, repo_type='dataset')
            return name, os.path.getsize(p)
        except Exception as e:
            print('retry', name, attempt, type(e).__name__, flush=True)
            time.sleep(10 * (attempt + 1))
    return name, 0

with ThreadPoolExecutor(8) as ex:
    futs = [ex.submit(up, p) for p in files if not p.endswith('.md')]
    for f in as_completed(futs):
        name, size = f.result()
        done += size
        print(f'{name} {size/1e6:.0f}MB total {done/1e9:.2f}GB {done/1e6/(time.time()-t0):.1f}MB/s', flush=True)
print('UPLOAD_DONE', flush=True)
PY
echo "upload restarted $!"
