import json

import requests

tok = [l.split("=", 1)[1].strip() for l in open(".env", encoding="utf-8") if l.startswith("AUTODL_TOKEN")][0]
H = {"Authorization": tok, "Content-Type": "application/json"}
base = "https://api.autodl.com"

tries = [
    ("POST", "/api/v1/dev/machine/region/list", {}),
    ("GET", "/api/v1/dev/machine/region/list", None),
    ("POST", "/api/v1/dev/machine/region/gpu_stock", {"region_sign": "westB"}),
    ("POST", "/api/v1/dev/machine/region/gpu_stock", {"gpu_type_name": "RTX 3090"}),
]
for method, path, body in tries:
    try:
        if method == "GET":
            r = requests.get(base + path, headers=H, timeout=30)
        else:
            r = requests.post(base + path, headers=H, json=body, timeout=30)
        txt = r.text
        print(method, path, r.status_code, txt[:400].replace("\n", " "))
    except Exception as e:  # noqa: BLE001
        print(method, path, "ERR", type(e).__name__, str(e)[:100])
