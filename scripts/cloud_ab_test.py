"""Run a controlled optimizer/LR A/B on the cloud from the 177k best checkpoint."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "/root/autodl-tmp/zh-common-sense-corpus"
PY = "/root/miniconda3/envs/t25/bin/python"

TMPL = """[model]
arch = "dense"
vocab_size = 32768
d_model = 1536
n_layers = 32
n_heads = 16
n_kv_heads = 4
ffn_hidden = 4096
max_seq_len = 512
tie_embeddings = true
rope_theta = 10000.0

[train]
data_dir = "data/processed/v4"
out_dir = "ab/{name}"
batch_size = 10
grad_accum = 1
lr = {lr}
min_lr = {min_lr}
warmup_steps = 100
max_steps = 179000
weight_decay = 0.01
beta1 = 0.9
beta2 = {beta2}
grad_clip = 1.0
eval_interval = 2000
eval_batches = 32
log_interval = 50
save_interval = 10000
best_save_interval = 100000
archive_interval = 100000
archive_keep = 0
save_optimizer = false
seed = 2030
run_name = "ab-{name}"
optimizer = "{opt}"
compile = true
fused_rms = true
grad_checkpoint = false
weights_dtype = "bf16"
param_norm_interval = 100
skip_grad_norm = 5000
skip_grad_norm_after = 1000
skip_grad_norm_late = 1000
skip_loss_factor = 0
peak_tflops = 165.0
sdpa_flash = true
block_shuffle = true
block_tokens = 8000000
block_mix = 4
doc_shuffle = true
"""

VARIANTS = [
    ("adamw_lr3e5", "adamw", 0.00003, 0.000003, 0.95),
    ("adamw_lr1e4", "adamw", 0.0001, 0.00001, 0.95),
    ("lion_lr5e5", "lion", 0.00005, 0.000005, 0.99),
]

RUNNER = """#!/bin/bash
set -x
cd {repo}
mkdir -p ab
for v in {variants}; do
  mkdir -p ab/$v
  cp checkpoints/v4_1b_cloud/best.pt ab/$v/last.pt
  {py} -u train/train.py --config ab/$v.toml --resume > ab/$v.log 2>&1
  echo "DONE $v"
  grep -a 'val_loss' ab/$v/metrics.jsonl | tail -1
done
echo AB_ALL_DONE
"""


def main():
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    names = []
    for name, opt, lr, min_lr, b2 in VARIANTS:
        names.append(name)
        cfg = TMPL.format(name=name, opt=opt, lr=lr, min_lr=min_lr, beta2=b2)
        with sftp.file(f"{REPO}/ab/{name}.toml", "w") as f:
            f.write(cfg)
    runner = RUNNER.format(repo=REPO, variants=" ".join(names), py=PY)
    with sftp.file("/root/autodl-tmp/ab_runner.sh", "w") as f:
        f.write(runner)
    c.exec_command("chmod +x /root/autodl-tmp/ab_runner.sh; "
                   "setsid nohup /root/autodl-tmp/ab_runner.sh > /root/autodl-tmp/ab.log 2>&1 < /dev/null &",
                   timeout=10)
    c.close()
    print("AB started")


if __name__ == "__main__":
    main()
