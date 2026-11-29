"""Tier-weighted dataset: store each doc once, sample tiers by weight.

Weights model how often a person meets that kind of knowledge, e.g.
T0=6, T1=3, T2/T3=2, U=4, F2=2, F1=1.
"""
from __future__ import annotations

import json

import numpy as np
import torch


class BucketDataset:
    def __init__(self, root: str, seq_len: int, weights: dict[str, float]):
        self.seq_len = seq_len
        self.meta = json.load(open(f"{root}/meta.json", encoding="utf-8"))
        self.bins = {}
        self.probs = {}
        total = 0.0
        for b, c in self.meta["counts"].items():
            if c["train"] > seq_len + 2:
                self.bins[b] = np.memmap(f"{root}/{b}_train.bin", dtype=np.uint16, mode="r")
                total += weights.get(b, 1.0) * c["train"]
        for b in self.bins:
            self.probs[b] = weights.get(b, 1.0) * self.meta["counts"][b]["train"] / total
        self.buckets = list(self.bins)
        self.p = np.array([self.probs[b] for b in self.buckets], dtype=np.float64)
        self.p /= self.p.sum()
        self.val_bins = {}
        for b, c in self.meta["counts"].items():
            if c["val"] > seq_len + 2:
                self.val_bins[b] = np.memmap(f"{root}/{b}_val.bin", dtype=np.uint16, mode="r")

    def get_batch(self, batch_size: int, device: str = "cuda"):
        choose = np.random.choice(len(self.buckets), size=batch_size, p=self.p)
        xs, ys = [], []
        for k in choose:
            data = self.bins[self.buckets[k]]
            i = int(np.random.randint(0, len(data) - self.seq_len - 1, dtype=np.int64))
            xs.append(data[i : i + self.seq_len])
            ys.append(data[i + 1 : i + 1 + self.seq_len])
        x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device)
        return x, y

    def val_batches(self, batch_size: int, n_batches: int):
        names = list(self.val_bins)
        if not names:
            raise ValueError("no val bins")
        for i in range(n_batches):
            b = names[i % len(names)]
            data = self.val_bins[b]
            start = int((i * 7919) % max(1, len(data) - self.seq_len - 2))
            x = np.stack([data[start : start + self.seq_len]])
            y = np.stack([data[start + 1 : start + 1 + self.seq_len]])
            yield torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))
