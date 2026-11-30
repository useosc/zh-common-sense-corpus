import torch

a = torch.load("checkpoints/model_v3/best.pt", map_location="cpu", weights_only=False)["model"]
b = torch.load("checkpoints/model_v3_mid/best.pt", map_location="cpu", weights_only=False)["model"]
tot_d = tot_w = 0.0
worst = []
for k in a:
    if k not in b:
        continue
    d = (b[k].float() - a[k].float()).norm().item()
    w = a[k].float().norm().item()
    tot_d += d ** 2
    tot_w += w ** 2
    if w > 1e-6:
        worst.append((d / w, k, d, w))
worst.sort(reverse=True)
print(f"overall relative L2 drift: {(tot_d ** 0.5) / (tot_w ** 0.5):.4f}")
for r, k, d, w in worst[:8]:
    print(f"  {r:.4f}  {k}  (|d|={d:.3f} |w|={w:.2f})")
