import json, os, time
import requests

tok = [l.split("=", 1)[1].strip() for l in open(".env", encoding="utf-8") if l.startswith("AUTODL_TOKEN")][0]
H = {"Authorization": tok, "Content-Type": "application/json"}
base = "https://api.autodl.com"

candidates = ["v-48g", "4090", "A100-40G", "v-32g-p", "4090D"]
for spec in candidates:
    body = {
        "req_gpu_amount": 1,
        "expand_system_disk_by_gb": 60,
        "gpu_spec_uuid": spec,
        "image_uuid": "base-image-l2t43iu6uk",
        "cuda_v_from": 118,
        "instance_name": "reranker-eval",
        "start_command": "sleep 1",
    }
    r = requests.post(f"{base}/api/v1/dev/instance/pro/create", headers=H, json=body, timeout=60)
    j = r.json()
    print(spec, r.status_code, j.get("code"), str(j.get("msg", ""))[:60], j.get("data"))
    if j.get("code") == "Success":
        open("instance_id.txt", "w").write(j["data"])
        break
