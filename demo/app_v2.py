"""Local comparison demo: v1 (2亿 tokens) vs v2 (25亿 tokens).

  pip install flask
  python demo/app_v2.py     # http://127.0.0.1:7862
"""
from __future__ import annotations

import os
import sys
import time

import torch
from flask import Flask, jsonify, request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {
    "v2": ("checkpoints/v2/best.pt", "tokenizer/artifacts/tokenizer.json"),
    "v1": ("D:/deepseek/common-sense-zh/checkpoints/common_100m/best.pt",
           "D:/deepseek/common-sense-zh/tokenizer/artifacts/tokenizer.json"),
}
_cache = {}
app = Flask(__name__)

PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>常识模型 v1 vs v2</title>
<style>
body{background:#0f1115;color:#e8eaf0;font:15px/1.6 -apple-system,"Microsoft YaHei",sans-serif;margin:0}
main{max-width:860px;margin:0 auto;padding:18px}
h1{font-size:17px;margin:0 0 4px}.sub{color:#8b93a7;font-size:12px;margin-bottom:14px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
textarea{width:100%;min-height:70px;background:#171a21;color:#e8eaf0;border:1px solid #2a3040;border-radius:10px;padding:10px;font:inherit}
button{background:#4f8cff;color:#fff;border:0;border-radius:9px;padding:8px 16px;font:inherit;cursor:pointer}
button:disabled{opacity:.5}
select,label{background:#171a21;color:#e8eaf0;border:1px solid #2a3040;border-radius:8px;padding:6px 8px;font:inherit}
.out{background:#171a21;border:1px solid #232733;border-radius:10px;padding:12px;margin-top:10px;white-space:pre-wrap}
.meta{color:#8b93a7;font-size:11px;margin-top:6px}
.chip{background:#1d2433;border:1px solid #2a3040;border-radius:999px;padding:3px 10px;font-size:12px;cursor:pointer;color:#c9d1e3}
</style></head><body><main>
<h1>常识模型对比：v1（2 亿 tokens） vs v2（25 亿 tokens）</h1>
<div class="sub">同结构 100.68M 参数；唯一变量是数据规模与配比。输入开头让它续写。</div>
<div class="row">
  <label>模型
    <select id="model">
      <option value="v2">v2（25 亿 tokens，BPB 1.167）</option>
      <option value="v1">v1（2 亿 tokens，BPB 1.305）</option>
    </select></label>
  <label>温度 <input id="temp" type="range" min="0" max="1.2" step="0.1" value="0.6" style="vertical-align:middle"> <span id="tv">0.6</span></label>
  <label>长度 <input id="n" type="number" value="60" min="10" max="200" style="width:70px"></label>
</div>
<div class="row" id="chips"></div>
<textarea id="q" placeholder="例如：中国的首都是 / 一天有 / 火警电话是 / 小明问：中午吃什么？妈妈说："></textarea>
<div class="row" style="margin-top:10px"><button id="go">生成</button><span id="status" class="meta"></span></div>
<div class="out" id="out">（输出会显示在这里）</div>
<div class="meta">提示：100M base 模型能力有限，输出可能不准确；这里看的是两个版本在同样输入下的差异。</div>
</main><script>
const chips=["中国的首都是","一天有","火警电话是","水在零下会","《静夜思》的作者是","小明问：中午吃什么？\\n妈妈说："];
const box=document.getElementById('chips');
chips.forEach(t=>{const b=document.createElement('span');b.className='chip';b.textContent=t.replace('\\\\n',' ');b.onclick=()=>{document.getElementById('q').value=t;};box.appendChild(b);});
document.getElementById('temp').oninput=e=>document.getElementById('tv').textContent=e.target.value;
async function run(){
  const q=document.getElementById('q').value.trim(); if(!q) return;
  const btn=document.getElementById('go'); btn.disabled=true;
  const st=document.getElementById('status'); st.textContent='生成中…';
  try{
    const r=await fetch('/api/gen',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({model:document.getElementById('model').value,q,n:+document.getElementById('n').value,temp:+document.getElementById('temp').value})});
    const j=await r.json();
    document.getElementById('out').textContent=j.text||j.error;
    st.textContent=`${j.tok_s.toFixed(1)} tok/s`;
  }catch(e){document.getElementById('out').textContent=String(e);st.textContent='出错';}
  btn.disabled=false;
}
document.getElementById('go').onclick=run;
</script></body></html>"""


def get_model(name: str):
    if name not in _cache:
        ckpt, tokp = MODELS[name]
        ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        cfg = ModelConfig(**ck["model_cfg"])
        m = build_model(cfg).to(DEVICE)
        m.load_state_dict(ck["model"])
        m.eval()
        _cache[name] = (m, Tokenizer.from_file(tokp))
    return _cache[name]


def generate(name: str, q: str, n: int, temp: float):
    m, tok = get_model(name)
    ids = tok.encode(q, add_special_tokens=False).ids
    x = torch.tensor([ids], device=DEVICE)
    t0 = time.time()
    with torch.no_grad():
        y = m.generate(x, max_new_tokens=n, temperature=temp, top_k=40,
                       eos_id=tok.token_to_id("<|endoftext|>"))
    return tok.decode(y[0].tolist(), skip_special_tokens=True), (y.shape[1] - len(ids)) / max(time.time() - t0, 1e-6)


@app.get("/")
def index():
    return PAGE


@app.post("/api/gen")
def gen_api():
    b = request.get_json(force=True)
    name = b.get("model", "v2")
    try:
        text, speed = generate(name, b.get("q", "").strip(), int(b.get("n", 60)), float(b.get("temp", 0.6)))
        return jsonify({"text": text, "tok_s": speed})
    except Exception as e:
        return jsonify({"text": "", "error": str(e), "tok_s": 0}), 500


if __name__ == "__main__":
    print(f"device={DEVICE}; open http://127.0.0.1:7862")
    app.run(host="127.0.0.1", port=7862, debug=False)
