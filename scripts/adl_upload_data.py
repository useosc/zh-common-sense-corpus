"""Upload processed parquet shards to the AutoDL instance with resume/skip.

  python scripts/adl_upload_data.py
"""
import glob
import json
import os
import time

import paramiko

info = json.load(open("ssh_info.json"))
REMOTE_DIR = "/root/autodl-tmp/zh-common-sense-corpus/data/processed"

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(info["proxy_host"], port=info["ssh_port"], username="root",
               password=info["root_password"], timeout=30, banner_timeout=30)
sftp = client.open_sftp()
try:
    sftp.stat(REMOTE_DIR)
except IOError:
    sftp.mkdir(REMOTE_DIR)

files = sorted(glob.glob("data/processed/train-*.parquet")) + sorted(glob.glob("data/processed/val-*.parquet"))
files += ["data/processed/stats.json"]
t0 = time.time()
done = 0
for path in files:
    name = os.path.basename(path)
    remote = f"{REMOTE_DIR}/{name}"
    size = os.path.getsize(path)
    try:
        if sftp.stat(remote).st_size == size:
            print("skip", name, flush=True)
            done += size
            continue
    except IOError:
        pass
    ts = time.time()
    sftp.put(path, remote)
    done += size
    print(f"put {name} {size/1e6:.0f}MB {size/(time.time()-ts)/1e6:.1f}MB/s "
          f"total={done/1e9:.2f}GB", flush=True)
print("UPLOAD_DONE", f"{done/1e9:.2f}GB", f"{time.time()-t0:.0f}s")
sftp.close()
client.close()
