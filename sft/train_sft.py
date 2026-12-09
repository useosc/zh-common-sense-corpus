"""SFT trainer for the v3 236M model (chat format, assistant-only loss)."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402
from swan import Swan  # noqa: E402
from exp import write as write_experiment  # noqa: E402

# load .env so SwanLab / API keys work when launched from a bare shell
_env = os.path.join(ROOT, ".env")
if os.path.exists(_env):
    for _line in open(_env, encoding="utf-8"):
        if "=" in _line and not _line.strip().startswith("#"):
            _k, _v = _line.strip().split("=", 1)
            os.environ.setdefault(_k, _v)


def build_example(tok, msgs, max_len):
    ids, labels = [], []
    im_start = tok.token_to_id("<|im_start|>")
    im_end = tok.token_to_id("<|im_end|>")
    for role, text in msgs:
        piece = tok.encode(f"{role}\n{text}\n", add_special_tokens=False).ids
        ids += [im_start] + piece + [im_end]
        if role == "assistant":
            labels += [-1] + piece + [im_end]
        else:
            labels += [-1] * (len(piece) + 2)
    if len(ids) > max_len:  # keep the assistant tail, not the prompt head
        ids = ids[-max_len:]
        labels = labels[-max_len:]
    return ids, labels


def load_rows(pattern):
    rows = []
    for path in sorted(glob.glob(pattern)):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096, columns=["messages"]):
            rows.extend(batch.column("messages").to_pylist())
    return rows


def collate(rows, tok, max_len, pad_id=0):
    """Pack several chat samples into fixed-length rows with block-diagonal attention.

    Returns x, y, attn_mask [B,1,L,L] (True = attend) and pos [B,L] (reset per sample).
    """
    samples = []
    for r in rows:
        msgs = json.loads(r)
        ids, labs = build_example(tok, msgs, max_len)
        if len(ids) < 9:
            continue
        # next-token shift: logits at t predict token t+1
        samples.append((ids[:-1], labs[1:]))
    if not samples:
        return None

    xs, ys, segs, poss = [], [], [], []
    cur_ids, cur_lab, cur_seg, cur_pos = [], [], [], []
    seg_id = 0

    def flush():
        nonlocal cur_ids, cur_lab, cur_seg, cur_pos, seg_id
        if not cur_ids:
            return
        n = len(cur_ids)
        pad = max_len - n
        xs.append(cur_ids + [pad_id] * pad)
        ys.append(cur_lab + [-1] * pad)
        segs.append(cur_seg + [-2] * pad)
        poss.append(cur_pos + [0] * pad)
        cur_ids, cur_lab, cur_seg, cur_pos = [], [], [], []
        seg_id = 0

    for ids, labs in samples:
        if len(ids) > max_len:
            ids, labs = ids[-max_len:], labs[-max_len:]
        if cur_ids and len(cur_ids) + len(ids) + 1 > max_len:
            flush()
        if cur_ids:  # document separator between packed samples
            cur_ids.append(pad_id)
            cur_lab.append(-1)
            cur_seg.append(-1)
            cur_pos.append(0)
        seg_id += 1
        cur_ids.extend(ids)
        cur_lab.extend(labs)
        cur_seg.extend([seg_id] * len(ids))
        cur_pos.extend(range(len(ids)))
    flush()

    B, L = len(xs), max_len
    x = torch.tensor(xs, dtype=torch.long)
    y = torch.tensor(ys, dtype=torch.long)
    seg = torch.tensor(segs, dtype=torch.long)
    pos = torch.tensor(poss, dtype=torch.long)
    same = seg.unsqueeze(2) == seg.unsqueeze(1)          # [B,L,L]
    causal = torch.arange(L).unsqueeze(1) >= torch.arange(L).unsqueeze(0)  # [i,j]: j <= i
    valid = seg >= 0
    mask = same & causal.unsqueeze(0) & valid.unsqueeze(2) & valid.unsqueeze(1)
    additive = torch.where(mask, 0.0, float("-inf")).unsqueeze(1)
    return x, y, additive, pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/model_v3/best.pt")
    ap.add_argument("--data", default="data/sft")
    ap.add_argument("--out", default="checkpoints/sft_v3")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--save-interval", type=int, default=500)
    ap.add_argument("--save-optimizer", action="store_true")
    ap.add_argument("--eval-interval", type=int, default=50)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = Tokenizer.from_file("tokenizer/artifacts/tokenizer.json")
    pad_id = tok.token_to_id("<|endoftext|>") or 0

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    mcfg = ModelConfig(**ck["model_cfg"])
    model = build_model(mcfg).to(device)
    model.load_state_dict(ck["model"])
    if args.dtype != "fp32":
        dt = torch.bfloat16 if args.dtype == "bf16" else torch.float16
        model = model.to(dt)
        print(f"weights in {args.dtype}", flush=True)
    print(f"loaded {args.ckpt} step={ck.get('step')}")

    train_rows = load_rows(os.path.join(args.data, "train-*.parquet"))
    val_rows = load_rows(os.path.join(args.data, "val-*.parquet"))
    random.seed(0)
    random.shuffle(train_rows)
    print(f"train={len(train_rows)} val={len(val_rows)}")

    from swan import Swan, make_run_name
    n_params = sum(p.numel() for p in model.parameters())
    run_name = make_run_name("sft", f"{n_params/1e9:.2f}B", f"{len(train_rows)}s",
                             f"ep{args.epochs}-lr{args.lr:g}")
    swan = Swan("zh-common-sense", run_name,
                {"stage": "sft", "ckpt": args.ckpt, "lr": args.lr, "epochs": args.epochs,
                 "bs": args.bs, "accum": args.accum, "max_len": args.max_len})
    sft_cfg = {"run_name": "v3-sft", "data_dir": args.data, "_config_path": args.ckpt}
    os.makedirs(args.out, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    start_step = 0
    last_path = os.path.join(args.out, "last.pt")
    if args.resume and os.path.exists(last_path):
        ck0 = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck0["model"])
        if "optimizer" in ck0:
            opt.load_state_dict(ck0["optimizer"])
        start_step = int(ck0.get("step", 0))
        print("resumed from", last_path, "step", start_step, flush=True)
    steps_per_epoch = math.ceil(len(train_rows) / (args.bs * args.accum))
    total_steps = steps_per_epoch * args.epochs
    warmup = min(200, total_steps // 20)
    log = open(os.path.join(args.out, "metrics.jsonl"), "a", encoding="utf-8")
    t0 = time.time() if False else __import__("time").time()
    step = start_step
    best = float("inf")
    bad_evals = 0
    early_stop = False

    def lr_at(s):
        if s < warmup:
            return args.lr * (s + 1) / warmup
        r = (s - warmup) / max(1, total_steps - warmup)
        return 0.05 * args.lr + 0.5 * (1 + math.cos(math.pi * r)) * (args.lr - 0.05 * args.lr)

    for epoch in range(args.epochs):
        if early_stop:
            break
        model.train()
        for i in range(0, len(train_rows) - args.bs * args.accum, args.bs * args.accum):
            batch = train_rows[i : i + args.bs * args.accum]
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for j in range(0, len(batch), args.bs):
                c = collate(batch[j : j + args.bs], tok, args.max_len, pad_id)
                if c is None:
                    continue
                x, y = c[0].to(device), c[1].to(device)
                mask, pos = c[2].to(device), c[3].to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss, _ = model(x, y, attn_mask=mask, pos=pos)
                (loss / (len(batch) / args.bs)).backward()
                total += loss.item() / (len(batch) / args.bs)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.step()
            step += 1
            if step % 20 == 0:
                rec = {"step": step, "loss": round(total, 4), "lr": round(lr_at(step), 8),
                       "elapsed_min": round((__import__("time").time() - t0) / 60, 1)}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                swan.log({"train/loss": rec["loss"], "train/lr": rec["lr"]}, step=step)
            if step % args.eval_interval == 0:
                model.eval()
                losses = []
                with torch.no_grad():
                    for k in range(0, min(len(val_rows), 400), args.bs):
                        c = collate(val_rows[k : k + args.bs], tok, args.max_len, pad_id)
                        if c is None:
                            continue
                        x, y = c[0].to(device), c[1].to(device)
                        mask, pos = c[2].to(device), c[3].to(device)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            _, loss, _ = model(x, y, attn_mask=mask, pos=pos)
                        losses.append(loss.item())
                model.train()
                v = sum(losses) / max(len(losses), 1)
                print("EVAL", step, round(v, 4), flush=True)
                swan.log({"val/loss": v}, step=step)
                if v < best:
                    best = v
                    bad_evals = 0
                    torch.save({"model": model.state_dict(), "model_cfg": mcfg.__dict__,
                                "step": step, "val_loss": v}, os.path.join(args.out, "best.pt"))
                else:
                    bad_evals += 1
                    if bad_evals >= args.patience:
                        print(f"EARLY_STOP step {step} val {v:.4f} best {best:.4f}", flush=True)
                        torch.save({"model": model.state_dict(), "model_cfg": mcfg.__dict__,
                                    "step": step}, os.path.join(args.out, "last.pt"))
                        early_stop = True
                        break
            if step % args.save_interval == 0:
                payload = {"model": model.state_dict(), "model_cfg": mcfg.__dict__, "step": step}
                if args.save_optimizer:
                    payload["optimizer"] = opt.state_dict()
                torch.save(payload, os.path.join(args.out, "last.pt"))
                os.makedirs(os.path.join(args.out, "archive"), exist_ok=True)
                torch.save({"model": model.state_dict(), "model_cfg": mcfg.__dict__, "step": step},
                           os.path.join(args.out, "archive", f"step_{step:06d}.pt"))
                arch = sorted(glob.glob(os.path.join(args.out, "archive", "step_*.pt")))
                for f in arch[:-1]:
                    try:
                        os.remove(f)
                    except OSError:
                        pass
            if args.max_minutes and (__import__("time").time() - t0) / 60 > args.max_minutes:
                print("time budget", flush=True)
                torch.save({"model": model.state_dict(), "model_cfg": mcfg.__dict__, "step": step},
                           os.path.join(args.out, "last.pt"))
                swan.finish()
                return
    torch.save({"model": model.state_dict(), "model_cfg": mcfg.__dict__, "step": step},
               os.path.join(args.out, "last.pt"))
    write_experiment(args.out, "sft", mcfg, sft_cfg, {"val_loss": round(best, 4)},
                     artifacts={"base_ckpt": args.ckpt})
    swan.finish()
    print("sft done", step)


if __name__ == "__main__":
    main()
