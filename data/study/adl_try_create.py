import json

import requests

tok = [l.split("=", 1)[1].strip() for l in open(".env", encoding="utf-8") if l.startswith("AUTODL_TOKEN")][0]
H = {"Authorization": tok, "Content-Type": "application/json"}
base = "https://api.autodl.com"

for spec in ("3090", "v-24g", "RTX3090", "v-32g"):
    body = {
        "req_gpu_amount": 1,
        "expand_system_disk_by_gb": 60,
        "gpu_spec_uuid": spec,
        "image_uuid": "base-image-l2t43iu6uk",
        "cuda_v_from": 118,
        "instance_name": "zh-1b-3090",
        "start_command": "sleep 1",
    }
    r = requests.post(base + "/api/v1/dev/instance/pro/create", headers=H, json=body, timeout=60)
    try:
        j = r.json()
    except Exception:
        print(spec, r.status_code, r.text[:200])
        continue
    print(spec, r.status_code, j.get("code"), str(j.get("msg", ""))[:120], j.get("data"))
    if j.get("code") == "Success":
        open("instance_id.txt", "w").write(j["data"])
        print("CREATED", j["data"])
        break
