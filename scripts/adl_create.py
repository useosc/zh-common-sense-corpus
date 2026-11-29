import json, os, time
import requests

tok = [l.split("=", 1)[1].strip() for l in open(".env") if l.startswith("AUTODL_TOKEN")][0]
H = {"Authorization": tok, "Content-Type": "application/json"}
base = "https://api.autodl.com"

candidates = [
    ("4090D", "4090D", "base-image-l2t43iu6uk", 118),
    ("v-48g", "4090-48G", "base-image-l2t43iu6uk", 118),
    ("v-32g-p", "4080S-32G", "base-image-l2t43iu6uk", 118),
]
for spec, label, image, cuda in candidates:
    body = {
        "req_gpu_amount": 1,
        "expand_system_disk_by_gb": 100,
        "gpu_spec_uuid": spec,
        "image_uuid": image,
        "cuda_v_from": cuda,
        "instance_name": "cs-corpus-v2",
        "start_command": "sleep 1",
    }
    r = requests.post(f"{base}/api/v1/dev/instance/pro/create", headers=H, json=body, timeout=60)
    j = r.json()
    print(label, r.status_code, j.get("code"), j.get("msg", "")[:120], j.get("data"))
    if j.get("code") == "Success":
        open("instance_id.txt", "w").write(j["data"])
        break
