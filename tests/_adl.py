import os, requests, json

tok = os.environ["AUTODL_TOKEN"]
H = {"Authorization": tok, "Content-Type": "application/json"}
base = "https://api.autodl.com"

r = requests.post(f"{base}/api/v1/dev/wallet/balance", headers=H, timeout=20)
print("balance", r.status_code, r.text[:300])

r = requests.post(f"{base}/api/v1/dev/instance/pro/list", headers=H, json={"page_index": 1, "page_size": 5}, timeout=20)
print("instances", r.status_code, r.text[:400])
