"""Token dataset: memmapped uint16 stream with a sequential block buffer.

The corpus (56GB) is larger than RAM, so random crops across the whole file
thrash the page cache. Instead we read 128MB blocks sequentially into memory and
sample random crops inside the block.
"""
from __future__ import annotations

import numpy as np
import torch


class TokenDataset:
    def __init__(self, root: str, seq_len: int, block_tokens: int = 64_000_000,
                 block_shuffle: bool = False):
        self.seq_len = seq_len
        self.path = f"{root}/train.bin"
        self.train = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.val = np.memmap(f"{root}/val.bin", dtype=np.uint16, mode="r")
        self.block = block_tokens
        self.block_shuffle = block_shuffle
        self.buf = None
        self.buf_off = 0
        self.pos = int(np.random.randint(0, max(len(self.train) - self.block, 1), dtype=np.int64))
        self.n_blocks = max(1, len(self.train) // self.block)
        self.order = np.random.permutation(self.n_blocks)
        self.ptr = 0

    def _refill(self) -> None:
        if self.block_shuffle:
            if self.ptr >= len(self.order):
                self.order = np.random.permutation(self.n_blocks)
                self.ptr = 0
            self.pos = int(self.order[self.ptr]) * self.block
            self.ptr += 1
        n = min(self.block, len(self.train) - self.pos)
        if n < self.seq_len + 2:
            self.pos = 0
            n = min(self.block, len(self.train))
        self.buf = np.fromfile(self.path, dtype=np.uint16, count=n, offset=self.pos * 2)
        self.buf_off = 0
        if not self.block_shuffle:
            self.pos = (self.pos + n) % max(len(self.train) - self.block, 1)

    def get_batch(self, batch_size: int, split: str = "train", device: str = "cuda"):
        data = self.train if split == "train" else self.val
        need = batch_size * self.seq_len + 1
        if split == "train":
            if self.buf is None or self.buf_off + need > len(self.buf):
                self._refill()
            src = self.buf
        else:
            src = data
        max_start = len(src) - self.seq_len - 1
        if max_start <= 0:
            raise ValueError(f"{split} split too small: {len(src)} tokens")
        ix = np.random.randint(0, max_start, size=batch_size, dtype=np.int64)
        x = np.stack([src[i : i + self.seq_len] for i in ix])
        y = np.stack([src[i + 1 : i + 1 + self.seq_len] for i in ix])
        if split == "train":
            self.buf_off += need
        x = torch.from_numpy(x.astype(np.int64))
        y = torch.from_numpy(y.astype(np.int64))
        return x.to(device), y.to(device)

    def val_loss_batches(self, batch_size: int, n_batches: int):
        data = self.val
        max_start = len(data) - self.seq_len - 1
        step = max(1, max_start // max(n_batches, 1))
        for i in range(n_batches):
            start = min(i * step, max_start)
            x = np.stack([data[start : start + self.seq_len]])
            y = np.stack([data[start + 1 : start + 1 + self.seq_len]])
            yield torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))
