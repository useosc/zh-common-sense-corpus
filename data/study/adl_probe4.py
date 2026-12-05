import json

import requests

tok = [l.split("=", 1)[1].strip() for l in open(".env", encoding="utf-8") if l.startswith("AUTODL_TOKEN")][0]
H = {"Authorization": tok, "Content-Type": "application/json"}
base = "https://api.autodl.com"

for region in ("westB", "westA", "northA", "eastA"):
    for name in ("RTX 3090", "RTX 4090", "RTX 4090D", "RTX 4080S", "RTX 5090", "RTX A4000"):
        r = requests.post(base + "/api/v1/dev/machine/region/gpu_stock", headers=H,
                          json={"region_sign": region, "gpu_type_name": name}, timeout=30)
        try:
            j = r.json()
        except Exception:
            continue
        data = j.get("data")
        if data:
            print(region, name, j.get("code"), str(data)[:300])
