import sys
import time

import requests

tok = [l.split("=", 1)[1].strip() for l in open(".env", encoding="utf-8") if l.startswith("AUTODL_TOKEN")][0]
H = {"Authorization": tok, "Content-Type": "application/json"}
if len(sys.argv) > 1:
    inst = sys.argv[1].strip()
else:
    inst = open("instance_id.txt").read().strip()
    print(f"WARNING: no uuid given, using instance_id.txt = {inst}")
print("releasing", inst)
base = "https://api.autodl.com"
r = requests.post(f"{base}/api/v1/dev/instance/pro/power_off", headers=H,
                  json={"instance_uuid": inst}, timeout=30)
print("power_off", r.status_code, r.json().get("code"), r.json().get("msg"))
time.sleep(20)
r = requests.post(f"{base}/api/v1/dev/instance/pro/release", headers=H,
                  json={"instance_uuid": inst}, timeout=30)
print("release", r.status_code, r.json().get("code"), r.json().get("msg"))
