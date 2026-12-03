import sys

import requests

tok = [l.split("=", 1)[1].strip() for l in open(".env", encoding="utf-8") if l.startswith("AUTODL_TOKEN")][0]
H = {"Authorization": tok, "Content-Type": "application/json"}
inst = sys.argv[1] if len(sys.argv) > 1 else open("instance_id.txt").read().strip()
print("power off", inst)
r = requests.post("https://api.autodl.com/api/v1/dev/instance/pro/power_off", headers=H,
                  json={"instance_uuid": inst}, timeout=30)
print(r.status_code, r.json().get("code"), r.json().get("msg"))
