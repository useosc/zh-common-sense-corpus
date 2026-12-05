import json

import requests

tok = [l.split("=", 1)[1].strip() for l in open(".env", encoding="utf-8") if l.startswith("AUTODL_TOKEN")][0]
H = {"Authorization": tok, "Content-Type": "application/json"}
base = "https://api.autodl.com"

for region in ("westB", "westA", "northA", "eastA", "southA", "westC", "centralA"):
    r = requests.post(base + "/api/v1/dev/machine/region/gpu_stock", headers=H,
                      json={"region_sign": region}, timeout=30)
    j = r.json()
    data = j.get("data") or []
    names = []
    for it in data:
        names.append((it.get("gpu_type_name"), it.get("gpu_spec_uuid"), it.get("stock")))
    print(region, j.get("code"), names[:8])
