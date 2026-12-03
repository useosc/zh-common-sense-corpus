"""Run bench_one.py in fresh subprocesses for a config list."""
from __future__ import annotations

import json
import subprocess
import sys

CONFIGS = [
    (512, 1, "bf16", "all", 32768),
    (512, 2, "bf16", "all", 32768),
    (512, 3, "bf16", "all", 32768),
    (512, 4, "bf16", "all", 32768),
    (512, 5, "bf16", "all", 32768),
    (512, 2, "bf16", "half", 32768),
    (512, 2, "bf16", "none", 32768),
    (256, 4, "bf16", "all", 32768),
    (768, 2, "bf16", "all", 32768),
    (1024, 1, "bf16", "all", 32768),
    (512, 2, "fp16", "all", 32768),
    (512, 2, "bf16", "all", 16384),
]

for seq, bs, dt, ck, voc in CONFIGS:
    r = subprocess.run([sys.executable, "data/study/bench_one.py",
                        str(seq), str(bs), dt, ck, str(voc)],
                       capture_output=True, text=True, timeout=900)
    out = (r.stdout or "").strip().splitlines()
    print(out[-1] if out else f"ERR {r.returncode} {r.stderr[-200:]}", flush=True)
