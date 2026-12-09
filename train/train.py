"""Config-driven trainer for the tiny bilingual LM family.

Usage:
  python train/train.py --config configs/dense_25m.toml
  python train/train.py --config configs/dense_25m.toml --max-minutes 240
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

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

from data import TokenDataset  # noqa: E402
from model import build_model, count_params  # noqa: E402
from model.base import ModelConfig  # noqa: E402
from swan import Swan  # noqa: E402
from exp import write as write_experiment  # noqa: E402


def get_lr(step: int, cfg: dict) -> float:
    warmup = cfg["warmup_steps"]
    if step < warmup:
        return cfg["lr"] * (step + 1) / warmup
    if cfg.get("lr_schedule") == "wsd":
        stable_end = int(cfg.get("stable_steps", cfg["max_steps"]))
        decay_end = int(cfg.get("decay_end", cfg["max_steps"]))
        if step < stable_end:
            return cfg["lr"]
        if step >= decay_end:
            return cfg["min_lr"]
        ratio = (step - stable_end) / max(1, decay_end - stable_end)
        coeff = 0.5 * (1 + math.cos(math.pi * ratio))
        return cfg["min_lr"] + coeff * (cfg["lr"] - cfg["min_lr"])
    if step >= cfg["max_steps"]:
        return cfg["min_lr"]
    ratio = (step - warmup) / max(1, cfg["max_steps"] - warmup)
    coeff = 0.5 * (1 + math.cos(math.pi * ratio))
    return cfg["min_lr"] + coeff * (cfg["lr"] - cfg["min_lr"])


def evaluate(model, ds: TokenDataset, cfg: dict, device: str) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y in ds.val_loss_batches(cfg["batch_size"], cfg["eval_batches"]):
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(x, y)
            losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def archive_ckpt(out_dir: str, model, opt, step: int, cfg: dict, model_cfg: ModelConfig,
                 keep: int = 3, tokens_seen: int = 0) -> None:
    arch = os.path.join(out_dir, "archive")
    os.makedirs(arch, exist_ok=True)
    path = os.path.join(arch, f"step_{step:06d}.pt")
    save_ckpt(path, model, opt, step, cfg, model_cfg, tokens_seen)
    files = sorted(glob.glob(os.path.join(arch, "step_*.pt")))
    for f in files[:-keep]:
        try:
            os.remove(f)
        except OSError:
            pass


def ensure_disk(need_gb: float, out_dir: str) -> bool:
    """Free space by deleting oldest archives / stale tmp files when low."""
    import shutil
    def free_gb() -> float:
        return shutil.disk_usage(out_dir).free / 1e9
    if free_gb() >= need_gb:
        return True
    for f in sorted(glob.glob(os.path.join(out_dir, "archive", "step_*.pt")),
                    key=os.path.getmtime):
        if free_gb() >= need_gb:
            break
        try:
            os.remove(f)
            print(f"disk: removed archive {os.path.basename(f)}", flush=True)
        except OSError:
            pass
    for f in glob.glob(os.path.join(out_dir, "*.tmp")):
        try:
            if os.path.getmtime(f) > time.time() - 900:
                continue
            os.remove(f)
            print(f"disk: removed stale tmp {os.path.basename(f)}", flush=True)
        except OSError:
            pass
    ok = free_gb() >= need_gb
    if not ok:
        print(f"disk: WARNING only {free_gb():.1f}G free, need {need_gb:.1f}G", flush=True)
    return ok


def save_ckpt(path: str, model, opt, step: int, cfg: dict, model_cfg: ModelConfig,
              tokens_seen: int = 0) -> None:
    if not ensure_disk(float(cfg.get("min_free_gb", 6.0)), cfg["out_dir"]):
        print(f"disk: skip save at step {step}", flush=True)
        return
    tmp = path + ".tmp"
    _sd = model.state_dict()
    if cfg.get("save_dtype") == "bf16":
        _sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v)
               for k, v in _sd.items()}
    payload = {
        "model": _sd,
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val": cfg.get("_best_val", float("inf")),
        "optimizer_type": type(opt).__name__,
        "data_meta": cfg.get("_data_meta", {}),
        "train_cfg": cfg,
        "model_cfg": model_cfg.__dict__,
    }
    if cfg.get("save_optimizer", True):
        payload["optimizer"] = opt.state_dict()
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--smoke", action="store_true", help="50 steps, tiny eval")
    args = ap.parse_args()

    with open(args.config, "rb") as f:
        full = tomllib.load(f)
    # load .env (API keys) without overriding existing environment
    try:
        for _line in open(".env", encoding="utf-8"):
            _line = _line.strip()
            if "=" in _line and not _line.startswith("#"):
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())
    except FileNotFoundError:
        pass
    mcfg = ModelConfig.from_dict(full["model"])
    cfg = full["train"]
    cfg["_config_path"] = args.config
    cfg.setdefault("grad_accum", 1)
    cfg.setdefault("eval_interval", 500)
    cfg.setdefault("eval_batches", 20)
    cfg.setdefault("log_interval", 10)
    cfg.setdefault("save_interval", 1000)
    cfg.setdefault("archive_interval", cfg["save_interval"])
    cfg.setdefault("archive_keep", 2)
    cfg.setdefault("weight_decay", 0.1)
    cfg.setdefault("beta1", 0.9)
    cfg.setdefault("beta2", 0.95)
    cfg.setdefault("grad_clip", 1.0)
    cfg.setdefault("seed", 1337)
    cfg.setdefault("num_workers", 0)
    cfg.setdefault("optimizer", "adamw")
    cfg.setdefault("muon_lr", 0.02)
    cfg.setdefault("muon_momentum", 0.95)
    cfg.setdefault("compile", False)
    cfg.setdefault("fused_rms", False)
    cfg.setdefault("grad_checkpoint", False)
    cfg.setdefault("weights_dtype", "bf16")
    cfg.setdefault("peak_tflops", 60.0)
    cfg.setdefault("param_norm_interval", 100)
    cfg.setdefault("compile_mode", "")
    cfg.setdefault("sdpa_flash", True)
    if not cfg["sdpa_flash"]:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        print("flash attention disabled (sm<80 or old torch)")
    if args.smoke:
        cfg["max_steps"] = 50
        cfg["eval_interval"] = 25
        cfg["eval_batches"] = 4
        cfg["save_interval"] = 25

    torch.manual_seed(cfg["seed"])
    verify_tokenizer(cfg["data_dir"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    os.makedirs(cfg["out_dir"], exist_ok=True)
    run_log = os.path.join(cfg["out_dir"], "metrics.jsonl")
    log_f = open(run_log, "a", encoding="utf-8")

    ds = TokenDataset(cfg["data_dir"], mcfg.max_seq_len,
                      block_shuffle=bool(cfg.get("block_shuffle", False)),
                      block_tokens=int(cfg.get("block_tokens", 16_000_000)),
                      block_mix=int(cfg.get("block_mix", 4)),
                      doc_shuffle=bool(cfg.get("doc_shuffle", True)))
    try:
        _dm = json.load(open(os.path.join(cfg["data_dir"], "meta.json"), encoding="utf-8"))
        total_tokens = int(_dm.get("tokens_train", 0))
        cfg["_data_meta"] = _dm
    except Exception:
        total_tokens = 0
    if cfg["fused_rms"]:
        import model.layers as _L
        def _rms_forward(self, x):
            import torch.nn.functional as _F
            return _F.rms_norm(x, (self.weight.shape[0],), self.weight, self.eps)
        _L.RMSNorm.forward = _rms_forward
    model = build_model(mcfg).to(device)
    if cfg["weights_dtype"] == "bf16" and cfg["optimizer"] == "lion":
        model = model.to(torch.bfloat16)
        print("weights=bfloat16")
    if cfg["grad_checkpoint"]:
        import types
        from torch.utils.checkpoint import checkpoint as _ckpt
        def _run_blocks(self, x, cos, sin, past_kvs=None, use_cache=False, attn_mask=None):
            for blk in self.blocks:
                x = _ckpt(lambda h, blk=blk: blk(h, cos, sin, use_cache=False,
                                                 attn_mask=attn_mask)[0],
                          x, use_reentrant=False, preserve_rng_state=False)
            return x, []
        model._run_blocks = types.MethodType(_run_blocks, model)
    from swan import make_run_name
    _data = os.path.basename(os.path.normpath(cfg["data_dir"]))
    run_id = cfg.get("run_name") or make_run_name(
        cfg.get("stage", "pretrain"), f"{n_all/1e9:.2f}B", _data,
        f"{cfg['optimizer']}-lr{cfg['lr']:g}")
    swan = Swan("zh-common-sense", run_id, {"model": mcfg.__dict__, "train": cfg})
    n_all = count_params(model)
    n_nonemb = count_params(model, non_embedding=True)
    print(f"model={mcfg.arch} params={n_all/1e6:.2f}M (non-embedding {n_nonemb/1e6:.2f}M)")
    try:
        swan.log({"model/params_b": n_all / 1e9, "model/params_nonemb_b": n_nonemb / 1e9,
                  "data/seq_len": mcfg.max_seq_len, "model/layers": mcfg.n_layers}, step=0)
    except Exception:
        pass

    if cfg["optimizer"] == "lion":
        from optim import Lion
        opt = Lion(model.parameters(), lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]),
                   weight_decay=cfg["weight_decay"])
    elif cfg["optimizer"] == "muon":
        from optim import Hybrid
        opt = Hybrid(model.named_parameters(), muon_lr=cfg["muon_lr"], adam_lr=cfg["lr"],
                     momentum=cfg["muon_momentum"], weight_decay=0.0,
                     betas=(cfg["beta1"], cfg["beta2"]))
    else:
        opt = torch.optim.AdamW(
            model.parameters(), lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]),
            weight_decay=cfg["weight_decay"], fused=True,
        )
    start_step = 0
    ck_tokens = 0
    ck_best = float("inf")
    ckpt_path = os.path.join(cfg["out_dir"], "last.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ck_opt = ck.get("optimizer_type")
        if ck_opt and ck_opt != type(opt).__name__:
            print(f"optimizer changed {ck_opt} -> {type(opt).__name__}: skip optimizer state")
        else:
            try:
                opt.load_state_dict(ck["optimizer"])
            except Exception as e:  # noqa: BLE001
                print(f"optimizer state incompatible ({type(e).__name__}: {e}); starting fresh")
                opt.state.clear()
        start_step = ck["step"]
        ck_tokens = int(ck.get("tokens_seen", 0) or 0)
        ck_best = float(ck.get("best_val", float("inf")))
        if not ck_tokens:
            _old = ck.get("train_cfg", {})
            try:
                ck_tokens = start_step * int(_old.get("batch_size", 1)) * \
                    int(_old.get("grad_accum", 1)) * int(mcfg.max_seq_len)
            except Exception:
                ck_tokens = 0
        ck_data = ck.get("data_meta", {})
        del ck
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"resumed from step {start_step} (tokens_seen={ck_tokens:,}, ckpt data={ck_data.get('tokens_train', '?')})")

    tokens_per_step = cfg["batch_size"] * cfg["grad_accum"] * mcfg.max_seq_len
    tokens_seen = ck_tokens if ck_tokens else start_step * tokens_per_step
    cfg["_best_val"] = ck_best
    print(f"tokens/step={tokens_per_step:,} max_steps={cfg['max_steps']} tokens_seen={tokens_seen:,}")
    os.makedirs(cfg["out_dir"], exist_ok=True)
    try:
        import socket
        run_meta = {
            "resumed_from_step": start_step,
            "tokens_seen_at_start": tokens_seen,
            "tokens_per_step": tokens_per_step,
            "data_meta": cfg.get("_data_meta", {}),
            "train_cfg": cfg,
            "host": socket.gethostname(),
            "env": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            },
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        json.dump(run_meta, open(os.path.join(cfg["out_dir"], "run_meta.json"), "w"),
                  ensure_ascii=False, indent=2)
    except Exception as e:  # noqa: BLE001
        print(f"run_meta write failed: {e}")
    train_model = model
    if cfg["compile"]:
        try:
            import triton.windows_utils as _wu
            _orig_norm = _wu.normalize_path
            _wu.normalize_path = lambda p: os.path.abspath(str(p)).replace("/", "\\")
            for _n, _m in list(sys.modules.items()):
                if _m is not None and getattr(_m, "normalize_path", None) is _orig_norm:
                    setattr(_m, "normalize_path", _wu.normalize_path)
        except Exception:
            pass
        train_model = torch.compile(model, mode=cfg["compile_mode"] or None)
        print("torch.compile enabled")
    model.train()
    t0 = time.time()
    t_log = t0
    loss_acc = 0.0
    best_val = float(cfg.get("_best_val", float("inf")))
    prev_pn = 0.0
    last_best_save = 0
    import collections
    loss_hist = collections.deque(maxlen=100)
    skipped = 0

    last_step = start_step
    for step in range(start_step, cfg["max_steps"]):
        last_step = step + 1
        lr = get_lr(step, cfg)
        muon_lr_now = 0.0
        if cfg["optimizer"] == "muon":
            scale = lr / cfg["lr"]
            ramp = min(1.0, (step - start_step + 1) / max(1, int(cfg.get("muon_warmup_steps", 100))))
            muon_lr_now = cfg["muon_lr"] * scale * ramp
            for g in opt.muon.param_groups:
                g["lr"] = muon_lr_now
            for g in opt.adam.param_groups:
                g["lr"] = cfg["lr"] * scale
        else:
            for g in opt.param_groups:
                g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(cfg["grad_accum"]):
            x, y = ds.get_batch(cfg["batch_size"], "train", device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = train_model(x, y)
                if mcfg.arch == "moe" and model.aux_loss is not None:
                    loss = loss + model.aux_loss
            (loss / cfg["grad_accum"]).backward()
            total_loss += loss.item() / cfg["grad_accum"]

        skip_loss = False
        if cfg.get("skip_loss_factor", 0) and len(loss_hist) >= 50:
            _m = sum(loss_hist) / len(loss_hist)
            if total_loss > _m * float(cfg["skip_loss_factor"]):
                skip_loss = True
        if skip_loss:
            skipped += 1
            opt.zero_grad(set_to_none=True)
        else:
            gn = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["grad_clip"] if cfg["grad_clip"] > 0 else 1e9))
            thr = float(cfg.get("skip_grad_norm_late", cfg.get("skip_grad_norm", 0)) or 0) \
                if step >= int(cfg.get("skip_grad_norm_after", 0)) \
                else float(cfg.get("skip_grad_norm", 0) or 0)
            if thr > 0 and gn > thr:
                skipped += 1
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()
        loss_hist.append(total_loss)
        tokens_seen += tokens_per_step

        loss_acc += total_loss
        if (step + 1) % cfg["log_interval"] == 0:
            now = time.time()
            tok_s = tokens_per_step * cfg["log_interval"] / max(now - t_log, 1e-6)
            step_ms = (now - t_log) / cfg["log_interval"] * 1000
            t_log = now
            pn = prev_pn
            if (step + 1) % cfg["param_norm_interval"] == 0 or prev_pn == 0.0:
                try:
                    pn = float(torch.nn.utils.get_total_norm(
                        [p.detach() for p in model.parameters()], norm_type=2))
                except Exception:
                    pn = prev_pn
                prev_pn = pn
            flops = 6.0 * n_all * tokens_per_step
            step_time_s = tokens_per_step / max(tok_s, 1e-6)
            mfu = flops / step_time_s / (cfg["peak_tflops"] * 1e12)
            rec = {
                "step": step + 1,
                "loss": round(loss_acc / cfg["log_interval"], 4),
                "lr": round(lr, 6),
                "muon_lr": round(muon_lr_now, 6),
                "grad_norm": round(gn, 4),
                "param_norm": round(pn, 4),
                "tok_per_s": round(tok_s),
                "step_ms": round(step_ms, 1),
                "tokens_seen": tokens_seen,
                "epoch": round(tokens_seen / total_tokens, 6) if total_tokens else 0,
                "mfu": round(mfu, 4),
                "skipped": skipped,
                "gpu_alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 2) if device == "cuda" else 0,
                "gpu_reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2) if device == "cuda" else 0,
                "elapsed_min": round((now - t0) / 60, 2),
            }
            print(json.dumps(rec), flush=True)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            swan.log({
                "train/loss": rec["loss"],
                "train/lr": rec["lr"],
                "train/muon_lr": rec["muon_lr"],
                "train/grad_norm": rec["grad_norm"],
                "train/param_norm": rec["param_norm"],
                "train/tok_per_s": rec["tok_per_s"],
                "train/step_ms": rec["step_ms"],
                "train/tokens_seen": rec["tokens_seen"],
                "train/epoch": rec["epoch"],
                "train/mfu": rec["mfu"],
                "train/skipped": rec["skipped"],
                "sys/gpu_alloc_gb": rec["gpu_alloc_gb"],
                "sys/gpu_reserved_gb": rec["gpu_reserved_gb"],
            }, step=step + 1)
            loss_acc = 0.0

        if (step + 1) % cfg["eval_interval"] == 0 or (step + 1) == cfg["max_steps"]:
            val = evaluate(model, ds, cfg, device)
            rec = {"step": step + 1, "val_loss": round(val, 4), "val_ppl": round(math.exp(val), 2)}
            print("EVAL", json.dumps(rec), flush=True)
            log_f.write(json.dumps({**rec, "eval": True}) + "\n")
            log_f.flush()
            swan.log({"val/loss": val, "val/ppl": math.exp(val), "val/best_loss": best_val},
                     step=step + 1)
            if val < best_val:
                best_val = val
                cfg["_best_val"] = val
                if (step + 1) - last_best_save >= cfg.get("best_save_interval", 2000):
                    save_ckpt(os.path.join(cfg["out_dir"], "best.pt"), model, opt, step + 1, cfg, mcfg,
                              tokens_seen)
                    last_best_save = step + 1

        if (step + 1) % cfg["save_interval"] == 0:
            save_ckpt(ckpt_path, model, opt, step + 1, cfg, mcfg, tokens_seen)
            if (step + 1) % cfg["archive_interval"] == 0:
                archive_ckpt(cfg["out_dir"], model, opt, step + 1, cfg, mcfg,
                             keep=cfg["archive_keep"], tokens_seen=tokens_seen)

        deadline_file = os.path.join(cfg["out_dir"], "deadline")
        if os.path.exists(deadline_file):
            try:
                if time.time() > float(open(deadline_file).read().strip()):
                    print(f"deadline file reached at step {step + 1}", flush=True)
                    save_ckpt(ckpt_path, model, opt, step + 1, cfg, mcfg, tokens_seen)
                    break
            except Exception:
                pass

        if args.max_minutes and (time.time() - t0) / 60 > args.max_minutes:
            print(f"time budget reached at step {step + 1}", flush=True)
            save_ckpt(ckpt_path, model, opt, step + 1, cfg, mcfg, tokens_seen)
            break

    save_ckpt(ckpt_path, model, opt, last_step, cfg, mcfg, tokens_seen)
    write_experiment(cfg["out_dir"], "pretrain", mcfg, cfg,
                     {"val_loss": round(best_val, 4) if "best_val" in dir() else None})
    swan.finish()
    log_f.close()
    print(f"done in {(time.time() - t0) / 60:.1f} min, best val={best_val:.4f}")


if __name__ == "__main__":
    main()
