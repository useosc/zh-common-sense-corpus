import json, time
import requests

tok = [l.split("=", 1)[1].strip() for l in open(".env") if l.startswith("AUTODL_TOKEN")][0]
H = {"Authorization": tok, "Content-Type": "application/json"}
base = "https://api.autodl.com"
inst = open("instance_id.txt").read().strip()
print("instance", inst)

for i in range(60):
    r = requests.get(f"{base}/api/v1/dev/instance/pro/status", headers=H,
                     params={"instance_uuid": inst}, timeout=30)
    st = r.json().get("data")
    print(i, st, flush=True)
    if st == "running":
        break
    time.sleep(10)

r = requests.get(f"{base}/api/v1/dev/instance/pro/snapshot", headers=H,
                 params={"instance_uuid": inst}, timeout=30)
d = r.json().get("data", {})
info = {k: d.get(k) for k in ("ssh_command", "proxy_host", "ssh_port", "root_password")}
print(json.dumps(info, indent=2))
open("ssh_info.json", "w").write(json.dumps(info))
