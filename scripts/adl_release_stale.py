import json
import time

import requests

tok = [l.split("=", 1)[1].strip() for l in open(".env", encoding="utf-8") if l.startswith("AUTODL_TOKEN")][0]
H = {"Authorization": tok, "Content-Type": "application/json"}
base = "https://api.autodl.com"
stale = "pro-7962b468c391"
cur = open("instance_id.txt").read().strip()
print("current pipeline instance:", cur)
print("releasing stale:", stale)
r = requests.post(f"{base}/api/v1/dev/instance/pro/power_off", headers=H,
                  json={"instance_uuid": stale}, timeout=30)
print("power_off", r.status_code, r.json().get("code"), r.json().get("msg"))
time.sleep(20)
r = requests.post(f"{base}/api/v1/dev/instance/pro/release", headers=H,
                  json={"instance_uuid": stale}, timeout=30)
print("release", r.status_code, r.json().get("code"), r.json().get("msg"))
