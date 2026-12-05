"""Upload step-tagged archive checkpoints from the cloud to ModelScope."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _l in open(os.path.join(ROOT, ".env"), encoding="utf-8"):
    if "=" in _l and not _l.strip().startswith("#"):
        _k, _v = _l.strip().split("=", 1)
        os.environ.setdefault(_k, _v)
TOKEN = os.environ.get("MODELSCOPE_API_TOKEN", "")
REPO_ID = "hellorobot/zh-common-sense-1b-checkpoints"

SYNC = f'''import glob, json, os, time
from modelscope.hub.api import HubApi

REPO = {REPO_ID!r}
BASE = "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/v4_1b_cloud"
STATE = "/root/autodl-tmp/ms_sync_state.json"

api = HubApi()
api.login({TOKEN!r})
print("login ok", flush=True)

while True:
    try:
        state = json.load(open(STATE)) if os.path.exists(STATE) else {{"uploaded": []}}
        uploaded = set(state.get("uploaded", []))
        files = sorted(glob.glob(BASE + "/archive/step_*.pt"))
        for f in files:
            name = os.path.basename(f)
            if name in uploaded:
                continue
            t0 = time.time()
            api.upload_file(repo_id=REPO, path_or_fileobj=f,
                            path_in_repo="archive/" + name, repo_type="dataset")
            uploaded.add(name)
            state["uploaded"] = sorted(uploaded)
            json.dump(state, open(STATE, "w"))
            print(f"uploaded {{name}} {{os.path.getsize(f)/1e9:.2f}}GB in {{time.time()-t0:.0f}}s", flush=True)

        best = os.path.join(BASE, "best.pt")
        if os.path.exists(best):
            st = os.stat(best)
            key = "best:" + str(int(st.st_mtime)) + "_" + str(st.st_size)
            if key not in uploaded:
                t0 = time.time()
                api.upload_file(repo_id=REPO, path_or_fileobj=best,
                                path_in_repo="best.pt", repo_type="dataset")
                uploaded.add(key)
                state["uploaded"] = sorted(uploaded)
                json.dump(state, open(STATE, "w"))
                print(f"uploaded best.pt {{st.st_size/1e9:.2f}}GB in {{time.time()-t0:.0f}}s", flush=True)
    except Exception as e:
        print("err", type(e).__name__, str(e)[:200], flush=True)
    time.sleep(900)
'''


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/ms_sync.py", "w") as f:
        f.write(SYNC)
    c.exec_command("pkill -f 'ms_sync.py'; sleep 1; cd /root/autodl-tmp && setsid nohup "
                   "/root/miniconda3/envs/t25/bin/python -u ms_sync.py "
                   "> /root/autodl-tmp/ms_sync.log 2>&1 < /dev/null &", timeout=10)
    c.close()
    print("ms sync restarted (archive/steps)")


if __name__ == "__main__":
    main()
