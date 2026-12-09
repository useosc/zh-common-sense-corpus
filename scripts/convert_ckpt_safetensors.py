"""Convert a .pt training checkpoint to bf16 safetensors (HF-compatible)."""
from __future__ import annotations

import json
import os
import sys

import torch
from safetensors.torch import save_file


def main():
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else src.replace(".pt", ".safetensors")
    ck = torch.load(src, map_location="cpu", weights_only=False)
    model = ck.get("model", ck)
    state = {}
    for k, v in model.items():
        state[k] = v.to(torch.bfloat16) if v.is_floating_point() else v
    save_file(state, dst, metadata={"step": str(ck.get("step", "")), "format": "pt"})
    cfg = ck.get("model_cfg") or {}
    with open(os.path.join(os.path.dirname(dst), "model_cfg.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print("saved", dst, round(os.path.getsize(dst) / 1e9, 2), "GB",
          "dtype", next(iter(state.values())).dtype)


if __name__ == "__main__":
    main()
