"""Wait for mid to finish, upload mid best, free disk, then start SFT v2."""
from __future__ import annotations

import json
import os
import time

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"


def run(c, cmd, timeout=120):
    _, out, err = c.exec_command(cmd, timeout=timeout)
    out.channel.recv_exit_status()
    return out.read().decode("utf-8", "ignore"), err.read().decode("utf-8", "ignore")


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    # wait for mid trainer to exit (max 40 min)
    for _ in range(80):
        out, _ = run(c, "pgrep -f '^/root/miniconda3/envs/t25/bin/python -u train/train.py' | wc -l")
        if out.strip() == "0":
            break
        time.sleep(30)
    out, _ = run(c, "tail -2 " + REPO + "/logs/mid_train.log")
    print("mid tail:\n", out)
    # upload mid best
    run(c, "cd " + REPO + " && " + PY + " -u sft/upload_stage.py --repo "
        "hellorobot/zh-common-sense-1b-mid --file checkpoints/mid_1b/best.pt "
        "--name mid_best.pt > logs/mid_upload.log 2>&1", timeout=900)
    out, _ = run(c, "tail -1 " + REPO + "/logs/mid_upload.log")
    print("mid upload:", out.strip())
    # free disk: keep best.pt only
    run(c, "rm -f " + REPO + "/checkpoints/mid_1b/last.pt; df -h / | tail -1")
    out, _ = run(c, "df -h / | tail -1")
    print("disk:", out.strip())
    # start SFT v2
    run(c, "cd " + REPO + " && setsid nohup " + PY + " -u sft/train_sft.py "
        "--ckpt checkpoints/mid_1b/best.pt --data data/sft_clean --out checkpoints/sft_1b_v2 "
        "--epochs 3 --bs 8 --accum 8 --lr 1.5e-5 --max-len 512 --dtype bf16 "
        "--save-interval 50 --eval-interval 50 --patience 3 "
        "> logs/sft_v2.log 2>&1 < /dev/null &", timeout=10)
    time.sleep(60)
    out, _ = run(c, "head -8 " + REPO + "/logs/sft_v2.log | grep -E 'loaded|train=|swanlab'; "
                    "tail -2 " + REPO + "/logs/sft_v2.log")
    print("sft:\n", out)
    c.close()


if __name__ == "__main__":
    main()
