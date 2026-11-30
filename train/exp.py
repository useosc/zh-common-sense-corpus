"""Write a machine-readable experiment record next to a checkpoint."""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess

import torch


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _tok_sha(path: str = "tokenizer/artifacts/tokenizer.json") -> str | None:
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()
    except OSError:
        return None


def write(out_dir: str, stage: str, mcfg, cfg: dict, results: dict,
          data_meta: dict | None = None, artifacts: dict | None = None,
          notes: str = "", duration_min: float | None = None) -> str:
    data = {}
    try:
        meta = json.load(open(os.path.join(cfg.get("data_dir", ""), "meta.json"), encoding="utf-8"))
        data = {
            "train_tokens": meta.get("tokens_train") or meta.get("tokens"),
            "val_tokens": meta.get("tokens_val"),
            "tokenizer_sha256_in_bins": meta.get("tokenizer_sha256"),
            "bytes_per_token": meta.get("bytes_per_token"),
        }
    except Exception:
        pass
    if data_meta:
        data.update(data_meta)
    rec = {
        "id": None,
        "name": cfg.get("run_name") or os.path.basename(out_dir.rstrip("/\\")),
        "date": __import__("datetime").date.today().isoformat(),
        "stage": stage,
        "model": {
            "arch": getattr(mcfg, "arch", "dense"),
            "d_model": mcfg.d_model, "n_layers": mcfg.n_layers, "n_heads": mcfg.n_heads,
            "n_kv_heads": mcfg.n_kv_heads, "ffn_hidden": mcfg.ffn_hidden,
            "max_seq_len": mcfg.max_seq_len, "vocab_size": mcfg.vocab_size,
            "tie_embeddings": mcfg.tie_embeddings,
        },
        "data": data,
        "tokenizer": {"path": "tokenizer/artifacts/tokenizer.json", "sha256": _tok_sha()},
        "config": cfg.get("_config_path"),
        "commit": _commit(),
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "duration_min": duration_min,
        "results": results,
        "artifacts": artifacts or {},
        "notes": notes,
    }
    try:
        n = sum(p.numel() for p in mcfg_model_params(mcfg))
        rec["model"]["params"] = int(n)
    except Exception:
        pass
    path = os.path.join(out_dir, "experiment.json")
    os.makedirs(out_dir, exist_ok=True)
    json.dump(rec, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", path, flush=True)
    return path


def mcfg_model_params(mcfg):
    """Rough parameter count from the config (no model instantiation)."""
    d, L, f = mcfg.d_model, mcfg.n_layers, mcfg.ffn_hidden
    kv = getattr(mcfg, "n_kv_heads", mcfg.n_heads)
    head_dim = d // mcfg.n_heads
    attn = 2 * d * d + 2 * d * (kv * head_dim)
    ffn = 3 * d * f
    emb = mcfg.vocab_size * d * (1 if mcfg.tie_embeddings else 2)
    return [emb + L * (attn + ffn) + 2 * d]
