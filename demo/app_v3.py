"""Local test site: v3 base continuation, SFT chat (streaming), metrics, probe.

  pip install flask
  python demo/app_v3.py      # http://127.0.0.1:7863
"""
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
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
V3_TOK = os.path.join(ROOT, "tokenizer/v3/tokenizer.json")
MODELS = {
    "sft": (os.path.join(ROOT, "checkpoints/sft_local/best.pt"), V3_TOK, "sft"),
    "sft-id": (os.path.join(ROOT, "checkpoints/sft_identity/best.pt"), V3_TOK, "sft"),
    "v3": (os.path.join(ROOT, "checkpoints/v3_local/best.pt"), V3_TOK, "base"),
    "mid": (os.path.join(ROOT, "checkpoints/mid_local/best.pt"), V3_TOK, "base"),
}
_cache = {}
_fast = {}
app = Flask(__name__)

STYLE = """
:root{--bg:#0f1115;--panel:#171a21;--line:#252b38;--txt:#e8eaf0;--dim:#8b93a7;--acc:#4f8cff}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--txt);font:15px/1.65 -apple-system,"Microsoft YaHei",sans-serif;margin:0}
nav{display:flex;gap:18px;padding:13px 22px;border-bottom:1px solid var(--line);align-items:center;position:sticky;top:0;background:rgba(15,17,21,.92);backdrop-filter:blur(6px);z-index:9}
nav b{color:#7aa2ff;font-weight:600}nav a{color:var(--dim);text-decoration:none;font-size:14px}nav a:hover{color:#fff}
main{max-width:880px;margin:0 auto;padding:22px 18px 60px}
h1{font-size:20px;margin:0 0 6px}h2{font-size:16px;margin:22px 0 8px}
.sub{color:var(--dim);font-size:12.5px;margin-bottom:16px}
.bar{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:12px}
select,input[type=number],textarea{background:var(--panel);color:var(--txt);border:1px solid var(--line);border-radius:9px;padding:7px 9px;font:inherit}
textarea{width:100%;min-height:64px;resize:vertical}
button{background:var(--acc);color:#fff;border:0;border-radius:9px;padding:8px 16px;font:inherit;cursor:pointer}
button.ghost{background:#232838;color:#c9d1e3}
button:disabled{opacity:.45;cursor:default}
.chat{display:flex;flex-direction:column;gap:12px;min-height:280px;max-height:56vh;overflow-y:auto;padding:14px;border:1px solid var(--line);border-radius:12px;background:#12151b;margin-bottom:12px}
.msg{display:flex;gap:9px;max-width:100%}
.msg .who{font-size:11px;color:var(--dim);min-width:34px;padding-top:4px}
.bubble{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:9px 12px;white-space:pre-wrap;word-break:break-word;max-width:100%}
.msg.user{flex-direction:row-reverse}
.msg.user .bubble{background:#1f2b45;border-color:#2b3a5c}
.msg.user .who{text-align:right}
.empty{color:#5c6478;font-size:13px;text-align:center;padding:60px 0}
.inrow{display:flex;gap:10px;align-items:flex-end}
.inrow textarea{flex:1}
.switch{display:flex;align-items:center;gap:7px;color:#c3cbdd;font-size:13.5px;user-select:none;cursor:pointer}
.switch input{accent-color:var(--acc);width:16px;height:16px}
.meta{color:var(--dim);font-size:11.5px}
table{width:100%;border-collapse:collapse;font-size:13.5px}th,td{border-bottom:1px solid var(--line);padding:7px 8px;text-align:left}
th{color:var(--dim);font-weight:500}.ok{color:#5fd28a}.bad{color:#ff7b7b}
.banner{background:#1b2130;border:1px solid var(--line);border-radius:10px;padding:10px 12px;font-size:13px;color:#c3cbdd;margin-bottom:16px}
.chip{display:inline-block;background:#1d2433;border:1px solid var(--line);border-radius:999px;padding:2px 10px;font-size:12px;margin:2px;cursor:pointer;color:#c9d1e3}
.chip:hover{border-color:#3a4a6a}
.cursor:after{content:"▌";color:var(--acc);animation:blink 1s infinite}
@keyframes blink{50%{opacity:0}}
"""

NAV = """<nav><b>中文常识模型</b>
<a href="/">概览</a><a href="/chat">对话</a><a href="/probe">常识探针</a>
<span style="flex:1"></span>
<a href="https://huggingface.co/hellorobot/zh-common-sense-236m-v3" target="_blank">HF 模型</a>
<a href="https://github.com/useosc/zh-common-sense-corpus" target="_blank">GitHub</a></nav>"""


def load(name: str):
    if name not in _cache:
        path, tokp, kind = MODELS[name]
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} 不存在")
        ck = torch.load(path, map_location=DEV, weights_only=False)
        cfg = ModelConfig(**ck["model_cfg"])
        m = build_model(cfg).to(DEV)
        dt = torch.bfloat16 if DEV == "cuda" else torch.float32
        m.load_state_dict({k: v.to(dt) for k, v in ck["model"].items()})
        m = m.to(dt)
        m.eval()
        _cache[name] = (m, Tokenizer.from_file(tokp), kind)
        if DEV == "cuda":
            try:
                from fast_infer import FastLM
                _fast[name] = FastLM(m)
                print(f"fast path ready for {name}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"fast path unavailable for {name}: {e}", flush=True)
    return _cache[name]


def warmup(name: str) -> None:
    try:
        m, tok, _ = load(name)
        ids = tok.encode("你好", add_special_tokens=False).ids
        fast = _fast.get(name)
        if fast is not None:
            list(fast.stream(ids, 20, 0.7, 40, None))
        else:
            with torch.no_grad():
                m.generate(torch.tensor([ids], device=DEV), max_new_tokens=20, temperature=0.7, top_k=40)
        print(f"warmed up {name}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"warmup skipped: {e}", flush=True)


def chat_ids(tok, messages, max_prompt: int = 480):
    msgs = list(messages)
    while True:
        text = ""
        for role, content in msgs:
            text += f"<|im_start|>{role}\n{content}\n<|im_end|>"
        text += "<|im_start|>assistant\n"
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) <= max_prompt or len(msgs) <= 1:
            return ids
        msgs = msgs[2:] if len(msgs) >= 3 else msgs[-1:]


def stream_ids(m, prompt_ids, n: int, temp: float, eos_id: int | None):
    """Yield generated token ids one at a time, with KV cache."""
    idx = torch.tensor([prompt_ids], device=DEV)
    past = None
    with torch.no_grad():
        for _ in range(n):
            cur = idx if past is None else idx[:, -1:]
            logits, _, past = m(cur, past_kvs=past, use_cache=True)
            logits = logits[:, -1, :].float()
            if temp <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temp
                if logits.size(-1) > 40:
                    v, _ = torch.topk(logits, 40)
                    logits[logits < v[:, [-1]]] = -float("inf")
                probs = torch.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
            tid = int(nxt.item())
            yield tid
            if eos_id is not None and tid == eos_id:
                return


def sse(obj) -> str:
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


def page(body: str) -> str:
    return f"<!doctype html><html lang=zh-CN><head><meta charset=utf-8>" \
           f"<meta name=viewport content='width=device-width,initial-scale=1'>" \
           f"<title>中文常识模型</title><style>{STYLE}</style></head>" \
           f"<body>{NAV}<main>{body}</main></body></html>"


@app.after_request
def _no_store(resp):
    # keep the browser from caching old UI/JS across restarts
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    return resp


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
<div class="banner">对话页已支持流式输出；SFT 模型会边生成边显示。</div>
<h2>指标对比</h2>
<table><tr><th>模型</th><th>val loss</th><th>常识探针</th><th>弃答率</th><th>BPB</th></tr>{trs}</table>
<h2>本轮改动</h2>
<ul>
<li>数据：73GB/1 源 → <b>186.7GB/3 源</b>，1,094 万唯一文档（去掉物理重复）</li>
<li>模型：100M → <b>236M</b>；训练 9.8 亿 tokens，按层级权重采样</li>
<li>mid 实验失败已记录（lr 过高导致遗忘）；SFT 改为直接从 v3 基座出发</li>
<li>推理：预加载 + 单模型缓存 + 流式输出，网页 ≈50 tok/s</li>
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
    opts = []
    if has_sft:
        opts.append('<option value="sft">SFT 对话模型</option>')
    if os.path.exists(MODELS["sft-id"][0]):
        opts.append('<option value="sft-id">SFT + 自我认知</option>')
    opts.append('<option value="v3">v3 基座（续写）</option>')
    if has_mid:
        opts.append('<option value="mid">mid 检查点（续写）</option>')
    body = f"""
<h1>对话测试</h1>
<div class="sub">流式输出；SFT 走 ChatML，基座模型只做续写。历史记忆关闭时每次只发当前问题。</div>
<div class="bar">
  <label>模型 <select id=m>{''.join(opts)}</select></label>
  <label class="switch"><input type=checkbox id=mem> 带历史记忆</label>
  <label>温度 <input id=temp type=range min=0 max=1.2 step=0.1 value=0.7> <span id=tv>0.7</span></label>
  <label>长度 <input id=n type=number value=120 min=16 max=400 style="width:76px"></label>
  <button class="ghost" id=clear>清空对话</button>
  <span id=st class=meta></span>
</div>
<div class="row" id=chips style="margin-bottom:10px"></div>
<div class="chat" id=chat><div class="empty">输入问题，或在下面点一个示例开始</div></div>
<div class="inrow">
  <textarea id=q placeholder="输入问题，Enter 发送，Shift+Enter 换行"></textarea>
  <button id=go>发送</button>
</div>
<div class="meta" style="margin-top:8px">提示：236M 模型事实错误很常见；这里看的是格式、语感和流式体验。</div>
<script>
const chips=["你好，请介绍一下你自己。","一天有多少个小时？","中国的首都是哪里？","中午吃什么比较好？","我感冒了应该注意什么？","相对论是什么？","讲个笑话吧。"];
const chipBox=document.getElementById('chips');
chips.forEach(t=>{{const b=document.createElement('span');b.className='chip';b.textContent=t;b.onclick=()=>{{document.getElementById('q').value=t;document.getElementById('q').focus();}};chipBox.appendChild(b);}});
document.getElementById('temp').oninput=e=>document.getElementById('tv').textContent=e.target.value;
const chat=document.getElementById('chat');
function addMsg(who,text){{
  const empty=chat.querySelector('.empty'); if(empty) empty.remove();
  const d=document.createElement('div'); d.className='msg '+who;
  const w=document.createElement('div'); w.className='who'; w.textContent=who==='user'?'你':'模型';
  const b=document.createElement('div'); b.className='bubble'; b.textContent=text;
  d.appendChild(w); d.appendChild(b); chat.appendChild(d); chat.scrollTop=chat.scrollHeight;
  return b;
}}
let history=[];
function renderEmpty(){{chat.innerHTML='<div class="empty">输入问题，或在下面点一个示例开始</div>';}}
document.getElementById('clear').onclick=()=>{{history=[];renderEmpty();}};
document.getElementById('q').addEventListener('keydown',e=>{{if(e.key==='Enter'&&!e.shiftKey){{e.preventDefault();run();}}}});
async function stream(url, payload, bubble){{
  const st=document.getElementById('st');
  const r=await fetch(url,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(payload)}});
  if(!r.ok){{bubble.textContent='错误 '+r.status;return '';}}
  const reader=r.body.getReader(); const dec=new TextDecoder(); let buf=''; let text='';
  bubble.classList.add('cursor');
  while(true){{
    const {{done,value}}=await reader.read(); if(done)break;
    buf+=dec.decode(value,{{stream:true}});
    let i;
    while((i=buf.indexOf('\\n\\n'))>=0){{
      const chunk=buf.slice(0,i); buf=buf.slice(i+2);
      for(const line of chunk.split('\\n')){{
        if(!line.startsWith('data: '))continue;
        let j; try{{j=JSON.parse(line.slice(6));}}catch(e){{continue;}}
        if(j.delta){{text+=j.delta;bubble.textContent=text;chat.scrollTop=chat.scrollHeight;}}
        if(j.tok_s) st.textContent=j.tok_s.toFixed(1)+' tok/s';
        if(j.error) bubble.textContent='错误：'+j.error;
      }}
    }}
  }}
  bubble.classList.remove('cursor');
  return text;
}}
async function run(){{
  const q=document.getElementById('q').value.trim(); if(!q)return;
  const model=document.getElementById('m').value;
  const useMem=document.getElementById('mem').checked;
  const btn=document.getElementById('go'); btn.disabled=true;
  document.getElementById('st').textContent='生成中…';
  addMsg('user',q); document.getElementById('q').value='';
  const bubble=addMsg('assistant','');
  try{{
    let text='';
    if(model==='sft'||model==='sft-id'){{
      const msgs = useMem ? history.concat([['user',q]]) : [['user',q]];
      text=await stream('/api/chat/stream',{{model,messages:msgs,n:+document.getElementById('n').value,temp:+document.getElementById('temp').value}},bubble);
      if(text){{history.push(['user',q]);history.push(['assistant',text]);}}
    }}else{{
      text=await stream('/api/gen/stream',{{model,q,n:+document.getElementById('n').value,temp:+document.getElementById('temp').value}},bubble);
    }}
  }}catch(e){{bubble.textContent=String(e);document.getElementById('st').textContent='出错';}}
  btn.disabled=false;
}}
document.getElementById('go').onclick=run;
document.getElementById('m').onchange=()=>{{history=[];renderEmpty();}};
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
<div class="sub">弃答率 {ab.get('summary',{}).get('unknown_abstain_rate',0)*100:.0f}%</div>
<table><tr><th>问题</th><th>弃答</th><th>输出（截断）</th></tr>{ab_rows}</table>
"""
    return page(body)


def _generate_ids(name: str, ids: list[int], n: int, temp: float, eos_id):
    m, tok, _ = load(name)
    fast = _fast.get(name)
    if fast is not None:
        return list(fast.stream(ids, n, temp, 40, eos_id))
    with torch.no_grad():
        y = m.generate(torch.tensor([ids], device=DEV), max_new_tokens=n,
                       temperature=temp, top_k=40, eos_id=eos_id)
    return y[0].tolist()[len(ids):]


def _stream_response(name: str, prompt_ids, n: int, temp: float, eos_id, t0):
    m, tok, _ = load(name)
    fast = _fast.get(name)
    buf_ids: list[int] = []
    prev = ""
    gen = fast.stream(prompt_ids, n, temp, 40, eos_id) if fast is not None else \
        stream_ids(m, prompt_ids, n, temp, eos_id)
    pending = ""
    pending_tokens = 0
    for tid in gen:
        buf_ids.append(tid)
        full = tok.decode(buf_ids, skip_special_tokens=True)
        if full.endswith("\ufffd"):
            continue  # wait for the rest of a multi-byte char
        delta = full[len(prev):]
        prev = full
        if delta:
            pending += delta
            pending_tokens += 1
            # batch small deltas: Windows loopback has ~40ms delayed-ACK per packet
            if pending_tokens >= 2:
                yield sse({"delta": pending})
                pending = ""
                pending_tokens = 0
    if pending:
        yield sse({"delta": pending})
    dt = max(time.time() - t0, 1e-6)
    yield sse({"tok_s": len(buf_ids) / dt, "done": True})


@app.post("/api/chat/stream")
def api_chat_stream():
    b = request.get_json(force=True)
    msgs = [(m[0], m[1]) for m in b.get("messages", [])]
    n, temp = int(b.get("n", 120)), float(b.get("temp", 0.7))
    name = b.get("model", "sft")
    name = name if name in ("sft", "sft-id") else "sft"
    m, tok, _ = load(name)
    ids = chat_ids(tok, msgs)
    t0 = time.time()
    return Response(_stream_response(name, ids, n, temp, tok.token_to_id("<|im_end|>"), t0),
                    mimetype="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/gen/stream")
def api_gen_stream():
    b = request.get_json(force=True)
    name = b.get("model", "v3")
    name = name if name in ("v3", "mid") else "v3"
    q = b.get("q", "")
    n, temp = int(b.get("n", 120)), float(b.get("temp", 0.7))
    m, tok, _ = load(name)
    ids = tok.encode(q, add_special_tokens=False).ids
    t0 = time.time()
    return Response(_stream_response(name, ids, n, temp, tok.token_to_id("<|endoftext|>"), t0),
                    mimetype="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/gen")
def api_gen():
    b = request.get_json(force=True)
    name = b.get("model", "v3")
    name = name if name in ("v3", "mid") else "v3"
    try:
        m, tok, _ = load(name)
        ids = tok.encode(b.get("q", ""), add_special_tokens=False).ids
        t0 = time.time()
        out = _generate_ids(name, ids, int(b.get("n", 120)), float(b.get("temp", 0.7)),
                            tok.token_to_id("<|endoftext|>"))
        text = tok.decode(out, skip_special_tokens=True)
        return jsonify({"text": text, "tok_s": len(out) / max(time.time() - t0, 1e-6)})
    except Exception as e:  # noqa: BLE001
        return jsonify({"text": "", "error": str(e), "tok_s": 0}), 500


@app.post("/api/chat")
def api_chat():
    b = request.get_json(force=True)
    msgs = [(m[0], m[1]) for m in b.get("messages", [])]
    name = b.get("model", "sft")
    name = name if name in ("sft", "sft-id") else "sft"
    try:
        m, tok, _ = load(name)
        ids = chat_ids(tok, msgs)
        t0 = time.time()
        out = _generate_ids(name, ids, int(b.get("n", 120)), float(b.get("temp", 0.7)),
                            tok.token_to_id("<|im_end|>"))
        text = tok.decode(out, skip_special_tokens=True).split("<|im_end|>")[0]
        return jsonify({"text": text, "tok_s": len(out) / max(time.time() - t0, 1e-6)})
    except Exception as e:  # noqa: BLE001
        return jsonify({"text": "", "error": str(e), "tok_s": 0}), 500


if __name__ == "__main__":
    print(f"device={DEV}; open http://127.0.0.1:7863")
    for _name in ("sft", "v3", "mid", "sft-id"):
        if os.path.exists(MODELS[_name][0]):
            warmup(_name)
    app.run(host="127.0.0.1", port=7863, threaded=True, debug=False)
