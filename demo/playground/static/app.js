const $ = (s) => document.querySelector(s);
const state = { meta: null, mode: "chat", busy: false, abort: null, history: [] };

function toast(msg, ms = 2200) {
  const t = $("#toast");
  t.textContent = msg; t.classList.remove("hidden");
  clearTimeout(t._t); t._t = setTimeout(() => t.classList.add("hidden"), ms);
}

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  return r.json();
}

function fmtVal(v) { return v == null ? "—" : Number(v).toFixed(4); }

async function refreshMeta() {
  state.meta = await api("/api/meta");
  const m = state.meta;
  $("#vocabBadge").textContent = `vocab ${m.vocab}`;
  $("#gpuBadge").textContent = `GPU ${m.gpu.free_gb}/${m.gpu.total_gb} GB`;
  const cards = $("#modelCards");
  cards.innerHTML = "";
  const sel = $("#chatModel");
  const prev = sel.value;
  sel.innerHTML = "";
  for (const [key, info] of Object.entries(m.models)) {
    if (info.kind !== "chat") continue;
    const opt = document.createElement("option");
    opt.value = key;
    opt.textContent = info.label;
    sel.appendChild(opt);
  }
  if ([...sel.options].some(o => o.value === prev)) sel.value = prev;
  else if ([...sel.options].some(o => o.value === "sft5")) sel.value = "sft5";
  for (const [key, info] of Object.entries(m.models)) {
    const loaded = m.loaded.includes(key);
    const el = document.createElement("div");
    el.className = "mcard" + (loaded ? " loaded" : "");
    el.dataset.key = key;
    el.innerHTML = `<span class="dot"></span><div><div class="name">${info.label}</div>
      <div class="desc">${info.desc}</div></div>`;
    el.onclick = async () => {
      if (!info.available) return toast("权重文件不存在：" + info.path);
      if (loaded) return toast(`${info.label} 已加载`);
      toast(`加载 ${info.label} …`);
      const r = await api("/api/load", { name: key });
      if (!r.ok) return toast("加载失败：" + r.err, 5000);
      toast(`${info.label} 已加载 (step ${r.meta.step}, val ${fmtVal(r.meta.val)})`);
      refreshMeta();
    };
    cards.appendChild(el);
  }
  const lm = m.loaded_meta;
  $("#modelInfo").textContent = Object.keys(lm).length
    ? Object.values(lm).map(x => `${x.name}: step ${x.step} · val ${fmtVal(x.val)} · ${x.params_m}M · ${x.dtype}`).join("\n")
    : "未加载模型，点击上方卡片加载（约 10–40 秒）";
  $("#specials").textContent = `特殊 token: im_start=${m.special.im_start} im_end=${m.special.im_end} eos=${m.special.eos} · 上下文 ${m.maxlen}`;
}

function addMsg(role, content, meta) {
  const el = document.createElement("div");
  el.className = "msg " + (role === "user" ? "user" : "bot");
  const body = document.createElement("div");
  body.className = "body"; body.textContent = content;
  el.appendChild(body);
  if (meta) {
    const m = document.createElement("div"); m.className = "meta";
    m.innerHTML = meta; el.appendChild(m);
  }
  $("#messages").appendChild(el);
  el.scrollIntoView({ behavior: "smooth", block: "end" });
  return { el, body, metaEl: meta ? el.querySelector(".meta") : null };
}

async function streamGen({ model, mode, prompt, history, el, metaEl, signal }) {
  const params = {
    model, mode, prompt, history,
    max_tokens: +$("#maxTokens").value,
    temperature: +$("#temp").value,
    top_k: +$("#topk").value,
    repetition: +$("#rep").value,
  };
  const res = await fetch("/api/generate", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params), signal,
  });
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "", text = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const parts = buf.split("\n\n");
    buf = parts.pop();
    for (const p of parts) {
      const line = p.trim();
      if (!line.startsWith("data:")) continue;
      const j = JSON.parse(line.slice(5));
      if (j.error) { toast("生成失败：" + j.error, 5000); return text; }
      if (j.delta) { text += j.delta; el.textContent = text; el.scrollIntoView({ block: "end" }); }
      if (j.done) {
        metaEl.innerHTML = `<span class="tag">${model}</span>${j.tokens} tokens · ${j.tok_s} tok/s · ${j.elapsed}s · prompt ${j.prompt_tokens} tok`;
      }
    }
  }
  return text;
}

async function sendChat() {
  if (state.busy) return;
  const q = $("#input").value.trim();
  if (!q) return;
  const model = state.mode === "base" ? "base" : ($("#chatModel").value || "sft5");
  if (!state.meta.loaded.includes(model)) {
    toast(`首次使用，加载 ${model} …`);
    const r = await api("/api/load", { name: model });
    if (!r.ok) return toast("加载失败：" + r.err, 5000);
    await refreshMeta();
  }
  state.busy = true;
  $("#sendBtn").disabled = true;
  $("#stopBtn").classList.remove("hidden");
  $("#input").value = "";
  addMsg("user", q);
  const bot = addMsg("bot", "▌", `<span class="tag">${model}</span>生成中…`);
  state.abort = new AbortController();
  const keep = !$("#noHistory").checked;
  const history = state.mode === "chat" && keep ? state.history.slice(-4) : [];
  const text = await streamGen({
    model, mode: state.mode, prompt: q, history,
    el: bot.body, metaEl: bot.metaEl, signal: state.abort.signal,
  });
  if (state.mode === "chat" && keep) {
    state.history.push({ role: "user", content: q }, { role: "assistant", content: text });
  }
  state.busy = false;
  $("#sendBtn").disabled = false;
  $("#stopBtn").classList.add("hidden");
}

$("#sendBtn").onclick = sendChat;
$("#stopBtn").onclick = () => { state.abort?.abort(); toast("已停止"); };
$("#input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); }
});
$("#clearBtn").onclick = () => {
  $("#messages").innerHTML = "";
  state.history = [];
  state.abort?.abort();
};

$("#chatTabs").onclick = (e) => {
  const b = e.target.closest("button"); if (!b) return;
  document.querySelectorAll("#chatTabs .tab").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  state.mode = b.dataset.mode;
  $("#chatMode").classList.toggle("hidden", state.mode === "compare");
  $("#compareMode").classList.toggle("hidden", state.mode !== "compare");
  $("#hint").textContent = state.mode === "chat"
    ? "chat 模式会套用 <|im_start|> 模板，并保留最近 6 条历史"
    : "base 模式是纯文本续写，不会“回答问题”";
  state.history = [];
};

document.querySelectorAll(".tools .tabs").forEach(tabs => {
  tabs.onclick = (e) => {
    const b = e.target.closest("button"); if (!b || !b.dataset.panel) return;
    tabs.querySelectorAll(".tab").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    $("#tokPanel").classList.toggle("hidden", b.dataset.panel !== "tok");
    $("#aboutPanel").classList.toggle("hidden", b.dataset.panel !== "about");
  };
});

const PRESETS = [
  ["你是谁？", "chat"],
  ["中国的首都是哪里？", "chat"],
  ["一年有几个月？", "chat"],
  ["感冒了应该怎么办？", "chat"],
  ["请用三句话介绍杭州。", "chat"],
  ["为什么天空是蓝色的？", "chat"],
];
const presets = $("#presets");
for (const [text, mode] of PRESETS) {
  const b = document.createElement("button");
  b.textContent = text;
  b.onclick = () => {
    if (mode === "chat" && state.mode !== "chat") {
      state.mode = "chat";
      document.querySelectorAll("#chatTabs .tab").forEach(x => x.classList.toggle("active", x.dataset.mode === "chat"));
      $("#chatMode").classList.remove("hidden"); $("#compareMode").classList.add("hidden");
    }
    $("#input").value = text; $("#input").focus();
  };
  presets.appendChild(b);
}

$("#exportBtn").onclick = () => {
  const rows = [...document.querySelectorAll("#messages .msg")].map(el => ({
    role: el.classList.contains("user") ? "user" : "assistant",
    content: el.querySelector(".body").textContent,
  }));
  const blob = new Blob([rows.map(r => JSON.stringify(r)).join("\n")], { type: "application/jsonl" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `conversation-${Date.now()}.jsonl`;
  a.click();
};

$("#cmpRun").onclick = async () => {
  const q = $("#cmpInput").value.trim();
  if (!q) return;
  for (const [key, target] of [["base", "#cmpBase"], ["sft", "#cmpSft"]]) {
    if (!state.meta.loaded.includes(key)) { toast(`请先加载 ${key}`); return; }
  }
  $("#cmpBase").textContent = "生成中…"; $("#cmpSft").textContent = "生成中…";
  for (const [key, target] of [["base", "#cmpBase"], ["sft", "#cmpSft"]]) {
    const el = $(target);
    const params = {
      model: key, mode: key === "sft" ? "chat" : "base", prompt: q, history: [],
      max_tokens: +$("#maxTokens").value, temperature: +$("#temp").value,
      top_k: +$("#topk").value, repetition: +$("#rep").value,
    };
    el.textContent = "";
    try {
      const res = await fetch("/api/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(params) });
      const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = "", text = "";
      while (true) {
        const { value, done } = await reader.read(); if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split("\n\n"); buf = parts.pop();
        for (const p of parts) {
          const line = p.trim(); if (!line.startsWith("data:")) continue;
          const j = JSON.parse(line.slice(5));
          if (j.delta) { text += j.delta; el.textContent = text; }
          if (j.done) el.textContent = text + `\n\n— ${j.tokens} tok · ${j.tok_s} tok/s`;
        }
      }
    } catch (e) { el.textContent = "失败：" + e; }
  }
};

async function tokenize() {
  const text = $("#tokInput").value;
  const r = await api("/api/tokenize", { text });
  const st = $("#tokStats");
  st.innerHTML = `${r.n_chars} 字符 → <b>${r.n_tokens}</b> tokens · 压缩比 ${r.ratio} 字符/token · roundtrip ${r.roundtrip ? "✅" : "❌"}`;
  const chips = $("#tokChips"); chips.innerHTML = "";
  for (const t of r.tokens) {
    const c = document.createElement("span");
    c.className = "chip";
    const hue = (t.id * 47) % 360;
    c.style.background = `hsl(${hue} 45% 22%)`;
    c.textContent = t.text === "" ? t.raw : t.text;
    c.title = `#${t.i}  id=${t.id}  hex=${t.bytes}`;
    c.onclick = () => { navigator.clipboard?.writeText(String(t.id)); toast(`已复制 id ${t.id}`); };
    chips.appendChild(c);
  }
}

$("#tokRun").onclick = tokenize;
$("#tokSample").onclick = () => {
  $("#tokInput").value = "中国的首都是一座历史悠久的城市，一年有十二个月。";
  tokenize();
};
$("#tokInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); tokenize(); }
});

setInterval(async () => {
  try {
    const s = await api("/api/stats");
    $("#gpuBadge").textContent = `GPU ${s.gpu.free_gb}/${s.gpu.total_gb} GB`;
  } catch (e) {}
}, 8000);

refreshMeta();
