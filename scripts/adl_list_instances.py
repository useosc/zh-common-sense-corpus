import json

import requests

tok = [l.split("=", 1)[1].strip() for l in open(".env", encoding="utf-8") if l.startswith("AUTODL_TOKEN")][0]
H = {"Authorization": tok, "Content-Type": "application/json"}
base = "https://api.autodl.com"
for path, body in (("/api/v1/dev/instance/pro/list", {"page_index": 1, "page_size": 20}),):
    try:
        r = requests.post(base + path, headers=H, json=body, timeout=30)
        j = r.json()
        data = j.get("data") or []
        print(path, r.status_code, "count", len(data))
        for it in data:
            print(" ", it.get("uuid"), it.get("status"), it.get("instance_name"), it.get("gpu_spec_uuid"))
    except Exception as e:  # noqa: BLE001
        print(path, "ERR", type(e).__name__, str(e)[:100])
