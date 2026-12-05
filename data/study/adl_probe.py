import json

import requests

tok = [l.split("=", 1)[1].strip() for l in open(".env", encoding="utf-8") if l.startswith("AUTODL_TOKEN")][0]
H = {"Authorization": tok, "Content-Type": "application/json"}
base = "https://api.autodl.com"

r = requests.post(base + "/api/v1/dev/instance/pro/list", headers=H,
                  json={"page_index": 1, "page_size": 20}, timeout=30)
j = r.json()
data = j.get("data")
print("list type", type(data).__name__)
if isinstance(data, dict):
    print("keys", list(data.keys()))
    items = data.get("list") or data.get("instances") or []
    for it in items:
        print(it.get("uuid"), it.get("status"), it.get("instance_name"), it.get("gpu_spec_uuid"))
else:
    print(str(data)[:300])

for path, body in (
    ("/api/v1/dev/user/balance", {}),
    ("/api/v1/dev/machine/region/list", {}),
    ("/api/v1/dev/machine/region/gpu_stock", {}),
):
    try:
        r = requests.post(base + path, headers=H, json=body, timeout=30)
        print(path, r.status_code, str(r.json())[:500])
    except Exception as e:  # noqa: BLE001
        print(path, "ERR", type(e).__name__, str(e)[:100])
