import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)

import torch
import torch.nn.functional as F

from model.layers import CausalSelfAttention

torch.manual_seed(0)
a = CausalSelfAttention(64, 4, 2)
x = torch.randn(1, 10, 64)
cos = torch.randn(1, 1, 10, 16)
sin = torch.randn(1, 1, 10, 16)
y1, _ = a(x, cos, sin)

L = 10
causal = torch.arange(L).unsqueeze(0) >= torch.arange(L).unsqueeze(1)
mask_true = causal.view(1, 1, L, L)
mask_inv = (~causal).view(1, 1, L, L)
y2, _ = a(x, cos, sin, attn_mask=mask_true)
y3, _ = a(x, cos, sin, attn_mask=mask_inv)
print("mask True=attend diff", (y1 - y2).abs().max().item())
print("mask inverted diff", (y1 - y3).abs().max().item())
