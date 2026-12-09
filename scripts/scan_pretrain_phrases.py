"""Scan train.bin for a token subsequence and print context. Runs on the cloud."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"

CODE = '''import numpy as np, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file("tokenizer/artifacts/tokenizer.json")
phrases = ["中国的首都是", "一年有几个月", "水在标准大气压下的沸点", "感冒了应该怎么办"]
path = "data/processed/v4/train.bin"
size = __import__("os").path.getsize(path)
chunk = 1 << 30  # 1GB
overlap = 64
for ph in phrases:
    ids = tok.encode(ph, add_special_tokens=False).ids
    pat = np.asarray(ids, dtype=np.uint16).tobytes()
    hits = 0
    ctx_examples = []
    with open(path, "rb") as f:
        prev = b""
        pos = 0
        while pos < size:
            buf = f.read(chunk)
            if not buf:
                break
            data = prev + buf
            start = 0
            while True:
                i = data.find(pat, start)
                if i < 0:
                    break
                hits += 1
                if len(ctx_examples) < 2:
                    s = max(0, i - 120)
                    e = min(len(data), i + len(pat) + 200)
                    seg = np.frombuffer(data[s:e], dtype=np.uint16)
                    ctx_examples.append(tok.decode(seg.tolist(), skip_special_tokens=True))
                start = i + 1
            prev = data[-overlap:] if len(data) > overlap else data
            pos += len(buf)
    print("PHRASE", ph, "hits", hits)
    for c in ctx_examples:
        print("  CTX:", c.replace("\\n", " ")[:220])
'''

def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file("/root/autodl-tmp/scan_phrase.py", "w") as f:
        f.write(CODE)
    _, out, err = c.exec_command("cd " + REPO + " && "
                                "/root/miniconda3/envs/t25/bin/python /root/autodl-tmp/scan_phrase.py",
                                timeout=1800)
    out.channel.recv_exit_status()
    print(out.read().decode("utf-8", "ignore"))
    print(err.read().decode("utf-8", "ignore")[-500:])
    c.close()


if __name__ == "__main__":
    main()
