"""Trainer with tier-weighted sampling (v3)."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import torch


def verify_tokenizer(data_dir: str, tok_path: str = 'tokenizer/artifacts/tokenizer.json') -> None:
    import hashlib, json, os
    meta_path = os.path.join(data_dir, 'meta.json')
    if not os.path.exists(meta_path) or not os.path.exists(tok_path):
        return
    meta = json.load(open(meta_path, encoding='utf-8'))
    want = meta.get('tokenizer_sha256')
    if not want:
        print('WARNING: meta.json has no tokenizer_sha256 (old bins)')
        return
    got = hashlib.sha256(open(tok_path, 'rb').read()).hexdigest()
    if got != want:
        raise SystemExit(f'tokenizer mismatch: bins={want[:12]} current={got[:12]}')
    print('tokenizer hash OK', got[:12])

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from data_weighted import BucketDataset  # noqa: E402
from swan import Swan  # noqa: E402
from exp import write as write_experiment  # noqa: E402
from model import build_model, count_params  # noqa: E402
from model.base import ModelConfig  # noqa: E402


def get_lr(step, cfg):
    if step < cfg["warmup_steps"]:
        return cfg["lr"] * (step + 1) / cfg["warmup_steps"]
    if step >= cfg["max_steps"]:
        return cfg["min_lr"]
    r = (step - cfg["warmup_steps"]) / max(1, cfg["max_steps"] - cfg["warmup_steps"])
    return cfg["min_lr"] + 0.5 * (1 + math.cos(math.pi * r)) * (cfg["lr"] - cfg["min_lr"])


def archive_ckpt(out_dir, model, opt, step, cfg, mcfg, keep=3):
    arch = os.path.join(out_dir, 'archive')
    os.makedirs(arch, exist_ok=True)
    path = os.path.join(arch, f'step_{step:06d}.pt')
    save_ckpt(path, model, opt, step, cfg, mcfg)
    files = sorted(glob.glob(os.path.join(arch, 'step_*.pt')))
    for f in files[:-keep]:
        try:
            os.remove(f)
        except OSError:
            pass


def save_ckpt(path, model, opt, step, cfg, mcfg):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                "train_cfg": cfg, "model_cfg": mcfg.__dict__}, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-from", default="", help="load weights only, fresh optimizer/schedule")
    args = ap.parse_args()
    full = tomllib.load(open(args.config, "rb"))
    mcfg = ModelConfig.from_dict(full["model"])
    cfg = full["train"]
    cfg["_config_path"] = args.config
    weights = full.get("weights", {})
    if args.smoke:
        cfg["max_steps"] = 50
        cfg["eval_interval"] = 25
        cfg["eval_batches"] = 4
        cfg["save_interval"] = 25

    torch.manual_seed(cfg.get("seed", 1))
    verify_tokenizer(cfg["data_dir"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(cfg["out_dir"], exist_ok=True)
    log = open(os.path.join(cfg["out_dir"], "metrics.jsonl"), "a", encoding="utf-8")
    ds = BucketDataset(cfg["data_dir"], mcfg.max_seq_len, weights)
    swan = Swan("zh-common-sense", cfg.get("run_name", "v3"), {"model": mcfg.__dict__, "weights": weights})
    print("bucket probs", {k: round(v, 3) for k, v in ds.probs.items()}, flush=True)
    model = build_model(mcfg).to(device)
    print(f"params {count_params(model)/1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            betas=(cfg.get("beta1", 0.9), cfg.get("beta2", 0.95)),
                            weight_decay=cfg.get("weight_decay", 0.1), fused=True)

    tps = cfg["batch_size"] * cfg["grad_accum"] * mcfg.max_seq_len
    model.train()
    if args.init_from:
        ck0 = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ck0["model"])
        print("initialized weights from", args.init_from, "step", ck0.get("step"), flush=True)
    start_step = 0
    last_path = os.path.join(cfg["out_dir"], "last.pt")
    if args.resume and os.path.exists(last_path):
        ck0 = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck0["model"])
        opt.load_state_dict(ck0["optimizer"])
        start_step = int(ck0.get("step", 0))
        print("resumed from", last_path, "step", start_step, flush=True)
    t0 = time.time()
    loss_acc = 0.0
    best = float("inf")
    for step in range(start_step, cfg["max_steps"]):
        lr = get_lr(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(cfg["grad_accum"]):
            x, y = ds.get_batch(cfg["batch_size"], device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(x, y)
            (loss / cfg["grad_accum"]).backward()
            total += loss.item() / cfg["grad_accum"]
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
        opt.step()
        loss_acc += total
        if (step + 1) % cfg.get("log_interval", 20) == 0:
            rec = {"step": step + 1, "loss": round(loss_acc / cfg["log_interval"], 4),
                   "lr": round(lr, 6), "tok_per_s": round(tps / ((time.time() - t0) / (step + 1))),
                   "elapsed_min": round((time.time() - t0) / 60, 1)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            swan.log({"train/loss": rec["loss"], "train/lr": rec["lr"], "train/tok_per_s": rec["tok_per_s"]}, step=step + 1)
            loss_acc = 0.0
        if (step + 1) % cfg["eval_interval"] == 0:
            model.eval()
            losses = []
            with torch.no_grad():
                for x, y in ds.val_batches(cfg["batch_size"], cfg["eval_batches"]):
                    x, y = x.to(device), y.to(device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _, l, _ = model(x, y)
                    losses.append(l.item())
            model.train()
            v = sum(losses) / len(losses)
            rec = {"step": step + 1, "val_loss": round(v, 4), "val_ppl": round(math.exp(v), 2)}
            print("EVAL", json.dumps(rec), flush=True)
            log.write(json.dumps({**rec, "eval": True}) + "\n")
            log.flush()
            swan.log({"val/loss": v, "val/ppl": math.exp(v)}, step=step + 1)
            if v < best:
                best = v
                save_ckpt(os.path.join(cfg["out_dir"], "best.pt"), model, opt, step + 1, cfg, mcfg)
        if (step + 1) % cfg.get("save_interval", 2000) == 0:
            save_ckpt(os.path.join(cfg["out_dir"], "last.pt"), model, opt, step + 1, cfg, mcfg)
            archive_ckpt(cfg["out_dir"], model, opt, step + 1, cfg, mcfg)
        if args.max_minutes and (time.time() - t0) / 60 > args.max_minutes:
            print("time budget", flush=True)
            break
    save_ckpt(os.path.join(cfg["out_dir"], "last.pt"), model, opt, cfg["max_steps"], cfg, mcfg)
    write_experiment(cfg["out_dir"], "pretrain", mcfg, cfg,
                     {"val_loss": round(best, 4) if "best" in dir() else None})
    swan.finish()
    print("done", round((time.time() - t0) / 60, 1), "min", flush=True)


if __name__ == "__main__":
    main()
