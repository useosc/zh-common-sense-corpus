import json
import requests

tok = [l.split("=", 1)[1].strip() for l in open(".env", encoding="utf-8") if l.startswith("AUTODL_TOKEN")][0]
H = {"Authorization": tok, "Content-Type": "application/json"}
base = "https://api.autodl.com"
for spec in ("cpu-96c-384g", "CPU-96", "cpu-64c", "v-32g-p"):
    body = {
        "req_gpu_amount": 1,
        "expand_system_disk_by_gb": 500,
        "gpu_spec_uuid": spec,
        "image_uuid": "base-image-l2t43iu6uk",
        "cuda_v_from": 118,
        "instance_name": "corpus-cpu",
        "start_command": "sleep 1",
    }
    r = requests.post(f"{base}/api/v1/dev/instance/pro/create", headers=H, json=body, timeout=60)
    j = r.json()
    print(spec, r.status_code, j.get("code"), str(j.get("msg", ""))[:80], j.get("data"))
    if j.get("code") == "Success":
        open("instance_id_cpu.txt", "w").write(j["data"])
        break
