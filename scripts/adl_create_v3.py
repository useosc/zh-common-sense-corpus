import json, os, time
import requests

tok = [l.split("=", 1)[1].strip() for l in open(".env") if l.startswith("AUTODL_TOKEN")][0]
H = {"Authorization": tok, "Content-Type": "application/json"}
base = "https://api.autodl.com"

candidates = [
    ("3090", "RTX3090-24G"),
    ("3080Ti", "RTX3080Ti-12G"),
    ("v-32g-p", "4080S-32G"),
    ("4090D", "4090D"),
]
for spec, label in candidates:
    body = {
        "req_gpu_amount": 1,
        "expand_system_disk_by_gb": 200,
        "gpu_spec_uuid": spec,
        "image_uuid": "base-image-l2t43iu6uk",
        "cuda_v_from": 118,
        "instance_name": "cs-v3",
        "start_command": "sleep 1",
    }
    r = requests.post(f"{base}/api/v1/dev/instance/pro/create", headers=H, json=body, timeout=60)
    j = r.json()
    print(label, r.status_code, j.get("code"), j.get("msg", "")[:80], j.get("data"))
    if j.get("code") == "Success":
        open("instance_id.txt", "w").write(j["data"])
        break
