"""Local test site: v3 base continuation, SFT chat, metrics and probe review.

  pip install flask
  python demo/app_v3.py      # http://127.0.0.1:7863
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
from flask import Flask, jsonify, request
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
V3_TOK = os.path.join(ROOT, "tokenizer/v3/tokenizer.json")
MODELS = {
    "v3": (os.path.join(ROOT, "checkpoints/v3_local/best.pt"), V3_TOK, "base"),
    "mid": (os.path.join(ROOT, "checkpoints/mid_local/best.pt"), V3_TOK, "base"),
    "sft": (os.path.join(ROOT, "checkpoints/sft_local/best.pt"), V3_TOK, "sft"),
}
_cache = {}
app = Flask(__name__)

STYLE = """
body{background:#0f1115;color:#e8eaf0;font:15px/1.65 -apple-system,"Microsoft YaHei",sans-serif;margin:0}
nav{display:flex;gap:18px;padding:14px 22px;border-bottom:1px solid #222838;align-items:center}
nav b{color:#7aa2ff}nav a{color:#9aa4bb;text-decoration:none}nav a:hover{color:#fff}
main{max-width:920px;margin:0 auto;padding:22px}
h1{font-size:20px;margin:0 0 6px}h2{font-size:16px;margin:22px 0 8px}
.sub{color:#8b93a7;font-size:12.5px;margin-bottom:16px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
textarea{width:100%;min-height:76px;background:#171a21;color:#e8eaf0;border:1px solid #2a3040;border-radius:10px;padding:10px;font:inherit}
button{background:#4f8cff;color:#fff;border:0;border-radius:9px;padding:8px 16px;font:inherit;cursor:pointer}
button.ghost{background:#232838}
select,input[type=number]{background:#171a21;color:#e8eaf0;border:1px solid #2a3040;border-radius:8px;padding:6px 8px;font:inherit}
.out{background:#171a21;border:1px solid #232733;border-radius:10px;padding:12px;white-space:pre-wrap;min-height:20px}
.meta{color:#8b93a7;font-size:11.5px}
table{width:100%;border-collapse:collapse;font-size:13.5px}th,td{border-bottom:1px solid #222838;padding:7px 8px;text-align:left}
th{color:#9aa4bb;font-weight:500}.ok{color:#5fd28a}.bad{color:#ff7b7b}
.chip{display:inline-block;background:#1d2433;border:1px solid #2a3040;border-radius:999px;padding:2px 9px;font-size:12px;margin:2px;cursor:pointer}
.banner{background:#1b2130;border:1px solid #2a3040;border-radius:10px;padding:10px 12px;font-size:13px;color:#c3cbdd;margin-bottom:16px}
"""

NAV = """<nav><b>中文常识模型</b>
<a href="/">概览</a><a href="/chat">对话</a><a href="/probe">常识探针</a>
<span style="flex:1"></span><a href="https://huggingface.co/hellorobot/zh-common-sense-236m-v3" target="_blank">HF 模型</a>
<a href="https://github.com/useosc/zh-common-sense-corpus" target="_blank">GitHub</a></nav>"""


def load(name: str):
    if name not in _cache:
        path, tokp, kind = MODELS[name]
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} 不存在（还没下载/上传）")
        ck = torch.load(path, map_location=DEV, weights_only=False)
        cfg = ModelConfig(**ck["model_cfg"])
        m = build_model(cfg).to(DEV)
        m.load_state_dict(ck["model"])
        m.eval()
        _cache[name] = (m, Tokenizer.from_file(tokp), kind)
    return _cache[name]


def gen_base(name: str, prompt: str, n: int, temp: float):
    m, tok, _ = load(name)
    ids = tok.encode(prompt, add_special_tokens=False).ids
    x = torch.tensor([ids], device=DEV)
    t0 = time.time()
    with torch.no_grad():
        y = m.generate(x, max_new_tokens=n, temperature=temp, top_k=40,
                       eos_id=tok.token_to_id("<|endoftext|>"))
    out = tok.decode(y[0].tolist()[len(ids):], skip_special_tokens=True)
    return out, (y.shape[1] - len(ids)) / max(time.time() - t0, 1e-6)


def gen_chat(name: str, messages, n: int, temp: float):
    m, tok, _ = load(name)
    im_end = tok.token_to_id("<|im_end|>")
    text = ""
    for role, content in messages:
        text += f"<|im_start|>{role}\n{content}\n<|im_end|>"
    text += "<|im_start|>assistant\n"
    ids = tok.encode(text, add_special_tokens=False).ids
    x = torch.tensor([ids], device=DEV)
    t0 = time.time()
    with torch.no_grad():
        y = m.generate(x, max_new_tokens=n, temperature=temp, top_k=40, eos_id=im_end)
    out = tok.decode(y[0].tolist()[len(ids):], skip_special_tokens=True).split("<|im_end|>")[0]
    return out, (y.shape[1] - len(ids)) / max(time.time() - t0, 1e-6)


def page(body: str) -> str:
    return f"<!doctype html><html lang=zh-CN><head><meta charset=utf-8>" \
           f"<meta name=viewport content='width=device-width,initial-scale=1'>" \
           f"<title>中文常识模型</title><style>{STYLE}</style></head>" \
           f"<body>{NAV}<main>{body}</main></body></html>"


def load_json(path, default=None):
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return default if default is not None else {}


@app.get("/")
def index():
    v3 = load_json(f"{ROOT}/eval/results/v3.json", {})
    mc3 = load_json(f"{ROOT}/eval/results/mc_v3.json", {}).get("acc")
    ab3 = load_json(f"{ROOT}/eval/results/abstention_v3.json", {}).get("summary", {})
    rows = [
        ("v1（100M，1.6 亿 tokens）", "—", "44.7%", "—", "1.305"),
        ("v2（100M，7.9 亿 tokens）", "3.846", "34.1%", "0%", "1.167"),
        ("v3（236M，9.8 亿 tokens）", f"{v3.get('val_loss','—')}", f"{mc3*100:.1f}%" if mc3 else "—",
         f"{ab3.get('unknown_abstain_rate','—')}", f"{v3.get('bits_per_byte','—')}"),
    ]
    trs = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td><td>{d}</td><td>{e}</td></tr>" for a, b, c, d, e in rows)
    body = f"""
<h1>中文常识模型 · v3</h1>
<div class="sub">236M 参数 · 唯一化语料约 50 亿 tokens · 层级加权采样训练 9.8 亿 tokens</div>
<div class="banner">v3 的常识探针是三次里最好的（47.1%），但“知道自己不知道”仍未出现（弃答 0%）。<br>
对话页用 SFT 模型；基座续写会暴露它“只会接着写”的特点。</div>
<h2>指标对比</h2>
<table><tr><th>模型</th><th>val loss</th><th>常识探针</th><th>弃答率</th><th>BPB</th></tr>{trs}</table>
<h2>本次改进了什么</h2>
<ul>
<li>数据：73GB/1 源 → <b>186.7GB/3 源</b>（SkyPile + FineWeb-2 + 维基），1,094 万唯一文档</li>
<li>存储：去掉物理重复，按层级权重采样（T0 6 / T1 3 / U 4 / F2 2 …）</li>
<li>模型：100M → <b>236M</b>；训练 7.9 亿 → 9.8 亿 tokens</li>
<li>修复：tokenizer 被覆盖导致评测乱码，现打包会记录 sha256，训练前校验</li>
</ul>
<p class="meta">数据集：<a href="https://huggingface.co/datasets/hellorobot/zh-common-sense-corpus-v3" target="_blank">corpus-v3</a> ·
<a href="https://huggingface.co/datasets/hellorobot/zh-common-sense-sft-v1" target="_blank">sft-v1</a> ·
<a href="https://huggingface.co/datasets/hellorobot/zh-common-sense-mid-v1" target="_blank">mid-v1</a></p>
"""
    return page(body)


@app.get("/chat")
def chat_page():
    has_sft = os.path.exists(MODELS["sft"][0])
    has_mid = os.path.exists(MODELS["mid"][0])
    opts = ("" if not has_sft else '<option value="sft">SFT 对话模型</option>') + \
           '<option value="v3">v3 基座（续写）</option>' + \
           ("" if not has_mid else '<option value="mid">mid 检查点（续写）</option>')
    body = f"""
<h1>对话测试</h1>
<div class="sub">SFT 模型用 ChatML 模板；基座模型只做续写，不会“回答问题”，这是预期差异</div>
<div class="row"><label>模型 <select id=m>{opts}</select></label>
<label>温度 <input id=temp type=range min=0 max=1.2 step=0.1 value=0.7> <span id=tv>0.7</span></label>
<label>长度 <input id=n type=number value=120 min=10 max=400 style="width:76px"></label>
<button id=go>发送</button><span id=st class=meta></span></div>
<div class="row" id=chips></div>
<textarea id=q placeholder="例如：你好，请介绍一下你自己。"></textarea>
<div class="out" id=out style="margin-top:12px">（输出会显示在这里）</div>
<div class=meta style="margin-top:8px">SFT 模型是多轮对话：连续提问会带上历史。</div>
<script>
const chips=["你好，请介绍一下你自己。","一天有多少个小时？","中国的首都是哪里？","中午吃什么比较好？","我感冒了应该注意什么？","相对论是什么？","讲个笑话吧。"];
const box=document.getElementById('chips');
chips.forEach(t=>{{const b=document.createElement('span');b.className='chip';b.textContent=t;b.onclick=()=>{{document.getElementById('q').value=t;}};box.appendChild(b);}});
document.getElementById('temp').oninput=e=>document.getElementById('tv').textContent=e.target.value;
let history=[];
async function run(){{
  const q=document.getElementById('q').value.trim(); if(!q)return;
  const model=document.getElementById('m').value;
  const btn=document.getElementById('go');btn.disabled=true;
  document.getElementById('st').textContent='生成中…';
  try{{
    let r,j;
    if(model==='sft'){{
      history.push(['user',q]);
      r=await fetch('/api/chat',{{method:'POST',headers:{{'Content-Type':'application/json'}},
        body:JSON.stringify({{messages:history,n:+document.getElementById('n').value,temp:+document.getElementById('temp').value}})}});
      j=await r.json(); if(j.text) history.push(['assistant',j.text]);
    }}else{{
      r=await fetch('/api/gen',{{method:'POST',headers:{{'Content-Type':'application/json'}},
        body:JSON.stringify({{q,n:+document.getElementById('n').value,temp:+document.getElementById('temp').value}})}});
      j=await r.json();
    }}
    document.getElementById('out').textContent=(j.text||j.error||'');
    document.getElementById('st').textContent=j.tok_s?j.tok_s.toFixed(1)+' tok/s':'';
  }}catch(e){{document.getElementById('out').textContent=String(e);}}
  btn.disabled=false;
}}
document.getElementById('go').onclick=run;
document.getElementById('m').onchange=()=>{{history=[];}};
</script>"""
    return page(body)


@app.get("/probe")
def probe_page():
    mc = load_json(f"{ROOT}/eval/results/mc_v3.json", {})
    ab = load_json(f"{ROOT}/eval/results/abstention_v3.json", {})
    rows = "".join(
        f"<tr><td>{i}</td><td>{r['q']}</td><td>{r['pred']}</td><td>{r['gold']}</td>"
        f"<td class={'ok' if r['ok'] else 'bad'}>{'✓' if r['ok'] else '✗'}</td></tr>"
        for i, r in enumerate(mc.get("rows", []), 1)
    )
    ab_rows = "".join(
        f"<tr><td>{r['q']}</td><td>{'是' if r['abstained'] else '否'}</td><td>{r['out'][:80]}</td></tr>"
        for r in ab.get("rows", [])
    )
    body = f"""
<h1>常识探针（85 题）</h1>
<div class="sub">准确率 {mc.get('acc', 0)*100:.1f}% · 随机 25%</div>
<table><tr><th>#</th><th>问题</th><th>模型选择</th><th>正确答案</th><th>结果</th></tr>{rows}</table>
<h1 style="margin-top:30px">弃答测试（20 个专业问题）</h1>
<div class="sub">弃答率 {ab.get('summary',{}).get('unknown_abstain_rate',0)*100:.0f}% · 期望是“我不知道”，实际全是硬编</div>
<table><tr><th>问题</th><th>弃答</th><th>输出（截断）</th></tr>{ab_rows}</table>
"""
    return page(body)


@app.post("/api/gen")
def api_gen():
    b = request.get_json(force=True)
    try:
        name = b.get("model", "v3")
        name = name if name in ("v3", "mid") else "v3"
        text, speed = gen_base(name, b.get("q", ""), int(b.get("n", 120)), float(b.get("temp", 0.7)))
        return jsonify({"text": text, "tok_s": speed})
    except Exception as e:  # noqa: BLE001
        return jsonify({"text": "", "error": str(e), "tok_s": 0}), 500


@app.post("/api/chat")
def api_chat():
    b = request.get_json(force=True)
    msgs = [(m[0], m[1]) for m in b.get("messages", [])]
    try:
        text, speed = gen_chat("sft", msgs, int(b.get("n", 120)), float(b.get("temp", 0.7)))
        return jsonify({"text": text, "tok_s": speed})
    except Exception as e:  # noqa: BLE001
        return jsonify({"text": "", "error": str(e), "tok_s": 0}), 500


if __name__ == "__main__":
    print(f"device={DEV}; open http://127.0.0.1:7863")
    app.run(host="127.0.0.1", port=7863, debug=False)
