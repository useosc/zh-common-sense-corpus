"""Check the runtime environment before training (local or cloud).

  python scripts/env_check.py

Exit code 0 = ok, 1 = blocking problem.
"""
from __future__ import annotations

import os
import shutil
import sys


def main():
    problems = []
    warns = []
    import torch
    py = sys.version.split()[0]
    print(f"python   {py}")
    print(f"torch    {torch.__version__}")
    print(f"cuda     {torch.version.cuda}  available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"gpu      {p.name}  {p.total_memory/1e9:.1f}GB  sm_{p.major}{p.minor}")
        if p.major < 8:
            problems.append("GPU compute capability < 8.0: bf16 training not viable")
        if p.major == 8 and p.minor == 9 and torch.__version__.startswith("2.0"):
            warns.append("sm89 + torch 2.0: flash attention backward unavailable (disable flash)")
    else:
        problems.append("CUDA not available")

    major, minor = (int(x) for x in py.split(".")[:2])
    if (major, minor) < (3, 10):
        warns.append(f"python {py} < 3.10: no tomllib, old swanlab, old tokenizers")
    if torch.__version__.startswith("2.0"):
        warns.append("torch 2.0: no F.rms_norm, no expandable_segments, compile+checkpoint bug")

    for mod in ("tokenizers", "numpy", "swanlab"):
        try:
            m = __import__(mod)
            print(f"{mod:9s}{getattr(m, '__version__', '?')}")
        except Exception:
            warns.append(f"{mod} missing")

    free = shutil.disk_usage(os.getcwd()).free / 1e9
    print(f"disk     {free:.1f}GB free")
    if free < 10:
        problems.append(f"disk free {free:.1f}GB < 10GB")

    for w in warns:
        print("WARN ", w)
    for p in problems:
        print("ERROR", p)
    if problems:
        return 1
    print("ENV_OK" if not warns else "ENV_OK_WITH_WARNINGS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
