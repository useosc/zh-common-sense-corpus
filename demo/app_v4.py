"""Web demo for the v4 1B base model (text continuation, fast path)."""
from __future__ import annotations

import json
import os
import sys
import time

import torch
from flask import Flask, Response, jsonify, request
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "demo"))

from fast_infer import FastLM  # noqa: E402
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = os.path.join(ROOT, "checkpoints/cloud_4090d/best_199000.pt")
TOK = os.path.join(ROOT, "tokenizer/v4/tokenizer.json")

app = Flask(__name__)
_state = {}

PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8">
<title>中文常识 1B v4（预训练原型）</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--line:#252b38;--txt:#e8eaf0;--dim:#8b93a7;--acc:#4f8cff}
*{box-sizing:border-box}body{background:var(--bg);color:var(--txt);font:15px/1.7 -apple-system,"Microsoft YaHei",sans-serif;margin:0}
main{max-width:820px;margin:0 auto;padding:28px 18px 60px}
h1{font-size:20px;margin:0 0 4px}.sub{color:var(--dim);font-size:13px;margin-bottom:18px}
textarea{width:100%;min-height:110px;background:var(--panel);color:var(--txt);border:1px solid var(--line);border-radius:10px;padding:10px;font:inherit;resize:vertical}
.bar{display:flex;gap:10px;align-items:center;margin:12px 0;flex-wrap:wrap}
input[type=number]{width:90px;background:var(--panel);color:var(--txt);border:1px solid var(--line);border-radius:8px;padding:6px 8px}
button{background:var(--acc);color:#fff;border:0;border-radius:8px;padding:8px 16px;font:inherit;cursor:pointer}
button:disabled{opacity:.5}
#out{white-space:pre-wrap;background:#12151b;border:1px solid var(--line);border-radius:10px;padding:14px;min-height:160px;margin-top:14px}
.meta{color:var(--dim);font-size:12.5px;margin-top:8px}
</style>
<main>
<h1>中文常识 1B · v4 预训练原型</h1>
<div class="sub">0.84B 参数，281 亿 token 语料，当前训练约 3,800 万 token（0.14% 语料）。这是<b>基座模型</b>，做的是文本续写，不是对话。</div>
<textarea id="p">中国的首都是</textarea>
<div class="bar">
  <label>长度 <input id="n" type="number" value="80" min="8" max="300"></label>
  <label>温度 <input id="temp" type="number" value="0.8" step="0.1" min="0" max="1.5"></label>
  <button id="go">生成</button>
</div>
<div id="out"></div>
<div class="meta" id="meta"></div>
</main>
<script>
const $=id=>document.getElementById(id);
$('go').onclick=async()=>{
  $('go').disabled=true;$('out').textContent='';$('meta').textContent='生成中…';
  const p=$('p').value;
  const r=await fetch('/api/gen/stream',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({q:p,n:+$('n').value,temp:+$('temp').value})});
  const rd=r.body.getReader();const dec=new TextDecoder();let buf='';
  while(true){const {done,value}=await rd.read();if(done)break;
    buf+=dec.decode(value,{stream:true});
    const parts=buf.split('\\n\\n');buf=parts.pop();
    for(const part of parts){const line=part.trim();if(!line.startsWith('data:'))continue;
      try{const j=JSON.parse(line.slice(5));if(j.delta)$('out').textContent+=j.delta;
        if(j.tok_s)$('meta').textContent='速度 '+j.tok_s.toFixed(0)+' tok/s';}catch(e){}}
  }
  $('go').disabled=false;
};
</script></html>"""


def load():
    ck = torch.load(CKPT, map_location=DEV, weights_only=False)
    cfg = ModelConfig(**ck["model_cfg"])
    dt = torch.bfloat16 if DEV == "cuda" else torch.float32
    m = build_model(cfg).to(DEV).to(dt)
    m.load_state_dict({k: v.to(dt) for k, v in ck["model"].items()})
    m.eval()
    tok = Tokenizer.from_file(TOK)
    print(f"loaded step {ck.get('step')} params {sum(p.numel() for p in m.parameters())/1e6:.0f}M", flush=True)
    fast = FastLM(m) if DEV == "cuda" else None
    if fast is not None:
        ids = tok.encode("你好，世界", add_special_tokens=False).ids
        list(fast.stream(ids, 8, 0.8, 40, None))
    _state["tok"] = tok
    _state["fast"] = fast
    _state["m"] = m
    _state["step"] = ck.get("step")


@app.get("/")
def index():
    return PAGE


@app.post("/api/gen/stream")
def gen_stream():
    b = request.get_json(force=True)
    tok = _state["tok"]
    fast = _state["fast"]
    q = b.get("q", "")
    n = int(b.get("n", 80))
    temp = float(b.get("temp", 0.8))
    mode = b.get("mode", "chat")
    if mode == "chat":
        prompt = f"<|im_start|>user\n{q}\n<|im_end|><|im_start|>assistant\n"
    else:
        prompt = q
    ids = tok.encode(prompt, add_special_tokens=False).ids or [0]
    eos = tok.token_to_id("<|endoftext|>")
    im_end = tok.token_to_id("<|im_end|>")
    stops = {eos} | ({im_end} if im_end is not None else set())

    def sse(obj):
        return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"

    def stream():
        t0 = time.time()
        buf, prev = [], ""
        gen = fast.stream(ids, n, temp, 40, eos) if fast is not None else None
        if gen is None:
            yield sse({"delta": "", "tok_s": 0})
            return
        for tid in gen:
            if im_end is not None and tid == im_end:
                break
            buf.append(tid)
            full = tok.decode(buf, skip_special_tokens=True)
            if full.endswith("\ufffd"):
                continue
            delta, prev = full[len(prev):], full
            if delta:
                yield sse({"delta": delta})
        yield sse({"tok_s": len(buf) / max(time.time() - t0, 1e-6), "done": True})

    return Response(stream(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    print(f"device={DEV}; step={_state.get('step')}")
    load()
    print("open http://127.0.0.1:7864", flush=True)
    app.run(host="127.0.0.1", port=7864, threaded=True, debug=False)
