#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
echo "== tokenizer mtime =="
ls -l --time-style=full-iso tokenizer/artifacts/tokenizer.json
ls -l --time-style=full-iso data/tokenized_v3/meta.json data/tokenized_mid/meta.json 2>/dev/null
echo "== tokenizer sanity =="
/root/miniconda3/envs/cs/bin/python - <<'PY'
from tokenizers import Tokenizer
tok = Tokenizer.from_file("tokenizer/artifacts/tokenizer.json")
s = "你好，世界。今天天气很好，我们去公园散步。"
ids = tok.encode(s, add_special_tokens=False).ids
print("ids", len(ids), ids[:10])
print("decode equal:", tok.decode(ids) == s, tok.decode(ids)[:40])
print("specials", tok.token_to_id("<|im_start|>"), tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>"))
PY
echo "== v3 model quick gen =="
/root/miniconda3/envs/cs/bin/python - <<'PY'
import sys, torch
sys.path.insert(0, ".")
from model import build_model
from model.base import ModelConfig
from tokenizers import Tokenizer
tok = Tokenizer.from_file("tokenizer/artifacts/tokenizer.json")
ck = torch.load("checkpoints/model_v3/best.pt", map_location="cuda", weights_only=False)
cfg = ModelConfig(**ck["model_cfg"])
m = build_model(cfg).cuda(); m.load_state_dict(ck["model"]); m.eval()
for q in ["中国的首都是", "一天有"]:
    ids = tok.encode(q, add_special_tokens=False).ids
    x = torch.tensor([ids], device="cuda")
    with torch.no_grad():
        y = m.generate(x, max_new_tokens=40, temperature=0.6, top_k=40, eos_id=0)
    print(q, "->", repr(tok.decode(y[0].tolist(), skip_special_tokens=False)[:120]))
PY
