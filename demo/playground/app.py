"""Local playground: pretrain completion + SFT chat + tokenizer tools."""
from __future__ import annotations

import json
import os
import sys
import threading
import time

import torch
from flask import Flask, Response, jsonify, request, send_from_directory
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "demo"))
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402
from fast_infer import FastLM  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(HERE, "static"), static_url_path="/static")

TOK = Tokenizer.from_file(os.path.join(ROOT, "tokenizer", "artifacts", "tokenizer.json"))
IM_S = TOK.token_to_id("<|im_start|>")
IM_E = TOK.token_to_id("<|im_end|>")
EOS = TOK.token_to_id("<|endoftext|>")
MAXLEN = 512

MODELS = {
    "base": {
        "label": "Pretrain Base",
        "desc": "预训练续训 199.6k 步（val 3.5731），纯文本续写",
        "path": "checkpoints/cloud_4090d/best_199000.pt",
        "kind": "base",
    },
    "sft": {
        "label": "SFT v1",
        "desc": "SFT 92k 数据 2 epoch（val 3.4190），chat 模板",
        "path": "checkpoints/cloud_4090d/sft_1b_best.pt",
        "kind": "chat",
    },
    "sft5": {
        "label": "SFT v5 (canonical identity)",
        "desc": "mid 起点 + 9,018 条，6 epoch lr5e-5（val 3.4894，早停）",
        "path": "checkpoints/cloud_4090d/sft_v5_best.pt",
        "kind": "chat",
    },
    "sft4": {
        "label": "SFT v4 (identity 2%)",
        "desc": "mid 起点 + 8,978 条，6 epoch lr5e-5（val 3.4974，早停）",
        "path": "checkpoints/cloud_4090d/sft_v4_best.pt",
        "kind": "chat",
    },
    "sft3": {
        "label": "SFT v3 (lr 5e-5)",
        "desc": "mid 起点 + 8,887 条，6 epoch lr5e-5（val 3.4931，早停）",
        "path": "checkpoints/cloud_4090d/sft_v3_best.pt",
        "kind": "chat",
    },
    "sft2": {
        "label": "SFT v2 (mid+cqia)",
        "desc": "mid 起点 + 8,887 条单源数据 3 epoch（val 3.6206）",
        "path": "checkpoints/cloud_4090d/sft_v2_best.pt",
        "kind": "chat",
    },
}

_state = {"lm": {}, "lock": threading.Lock(), "meta": {}}


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def load_model(name: str) -> dict:
    if name in _state["lm"]:
        return _state["meta"][name]
    info = MODELS[name]
    path = _abs(info["path"])
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    mcfg = ModelConfig(**ck["model_cfg"])
    model = build_model(mcfg)
    model.load_state_dict(ck["model"])
    model = model.to("cuda").to(torch.bfloat16).eval()
    lm = FastLM(model)
    _state["lm"][name] = lm
    meta = {
        "name": name,
        "step": int(ck.get("step", 0)),
        "val": ck.get("val_loss") or ck.get("best_val"),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "dtype": "bf16",
        "maxlen": MAXLEN,
    }
    _state["meta"][name] = meta
    return meta


def unload_others(keep: str) -> None:
    for k in list(_state["lm"]):
        if k != keep:
            _state["lm"].pop(k, None)
            _state["meta"].pop(k, None)
            torch.cuda.empty_cache()


def build_chat(history: list[dict], user: str) -> str:
    parts = []
    for m in history:
        role = "assistant" if m.get("role") == "assistant" else "user"
        parts.append(f"<|im_start|>{role}\n{m.get('content','')}\n<|im_end|>")
    parts.append(f"<|im_start|>user\n{user}\n<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def gpu_mem() -> dict:
    free, total = torch.cuda.mem_get_info()
    return {"free_gb": round(free / 1e9, 2), "total_gb": round(total / 1e9, 2)}


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/meta")
def meta():
    return jsonify({
        "models": {k: {**v, "available": os.path.exists(_abs(v["path"]))} for k, v in MODELS.items()},
        "loaded": list(_state["lm"].keys()),
        "loaded_meta": _state["meta"],
        "vocab": len(TOK.get_vocab()),
        "special": {"im_start": IM_S, "im_end": IM_E, "eos": EOS},
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu": gpu_mem(),
        "maxlen": MAXLEN,
    })


@app.post("/api/load")
def load():
    name = (request.get_json(force=True) or {}).get("name")
    if name not in MODELS:
        return jsonify({"ok": False, "err": "unknown model"}), 400
    try:
        with _state["lock"]:
            try:
                info = load_model(name)
            except torch.cuda.OutOfMemoryError:
                unload_others(name)
                info = load_model(name)
        return jsonify({"ok": True, "meta": info, "gpu": gpu_mem()})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "err": f"{type(e).__name__}: {e}"}), 500


@app.post("/api/unload")
def unload():
    name = (request.get_json(force=True) or {}).get("name")
    with _state["lock"]:
        _state["lm"].pop(name, None)
        _state["meta"].pop(name, None)
        torch.cuda.empty_cache()
    return jsonify({"ok": True, "gpu": gpu_mem()})


@app.post("/api/generate")
def generate():
    b = request.get_json(force=True)
    name = b.get("model", "base")
    mode = b.get("mode") or MODELS.get(name, {}).get("kind", "base")
    user = (b.get("prompt") or "").strip()
    history = b.get("history") or []
    n = max(1, min(int(b.get("max_tokens", 200)), MAXLEN))
    temp = float(b.get("temperature", 0.8))
    top_k = int(b.get("top_k", 40))
    rep = float(b.get("repetition", 1.0))

    if name not in _state["lm"]:
        try:
            load_model(name)
        except Exception as e:  # noqa: BLE001
            return jsonify({"ok": False, "err": f"load failed: {e}"}), 500

    if mode == "chat":
        prompt = build_chat(history, user)
        stop_id = IM_E
    else:
        prompt = user
        stop_id = EOS
    ids = TOK.encode(prompt, add_special_tokens=False).ids
    if not ids:
        ids = [EOS]
    if len(ids) >= MAXLEN:
        ids = ids[-(MAXLEN - 1):]
    lm = _state["lm"][name]

    def stream():
        t0 = time.time()
        buf: list[int] = []
        prev = ""
        emitted = 0
        try:
            for tid in lm.stream(ids, n, temp, top_k, stop_id, rep):
                buf.append(tid)
                full = TOK.decode(buf, skip_special_tokens=True)
                if full.endswith("\ufffd"):
                    continue
                delta, prev = full[len(prev):], full
                if delta:
                    emitted += 1
                    yield "data: " + json.dumps({"delta": delta}, ensure_ascii=False) + "\n\n"
            dt = max(time.time() - t0, 1e-6)
            yield "data: " + json.dumps({
                "done": True,
                "tokens": len(buf),
                "tok_s": round(len(buf) / dt, 1),
                "elapsed": round(dt, 2),
                "prompt_tokens": len(ids),
            }) + "\n\n"
        except Exception as e:  # noqa: BLE001
            yield "data: " + json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n\n"

    return Response(stream(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/tokenize")
def tokenize():
    b = request.get_json(force=True) or {}
    text = b.get("text", "")
    enc = TOK.encode(text, add_special_tokens=False)
    toks = []
    for i, (tid, off) in enumerate(zip(enc.ids, enc.offsets)):
        a, bidx = off
        piece = text[a:bidx]
        toks.append({
            "i": i,
            "id": int(tid),
            "text": piece,
            "raw": TOK.decode([tid]),
            "bytes": TOK.decode([tid]).encode("utf-8").hex(),
            "special": tid in (IM_S, IM_E, EOS),
        })
    back = TOK.decode(enc.ids, skip_special_tokens=False)
    return jsonify({
        "tokens": toks,
        "n_tokens": len(enc.ids),
        "n_chars": len(text),
        "ratio": round(len(text) / max(len(enc.ids), 1), 2),
        "roundtrip": back == text,
        "back": back,
    })


@app.post("/api/detokenize")
def detokenize():
    b = request.get_json(force=True) or {}
    ids = [int(x) for x in b.get("ids", [])]
    return jsonify({"text": TOK.decode(ids, skip_special_tokens=False)})


@app.get("/api/stats")
def stats():
    return jsonify({"gpu": gpu_mem(), "loaded": list(_state["lm"].keys())})


if __name__ == "__main__":
    print("open http://127.0.0.1:7865", flush=True)
    app.run(host="127.0.0.1", port=7865, threaded=True, debug=False)
