"""Token dataset: memmapped uint16 stream with multi-block mixing.

The corpus is much larger than RAM, so random crops across the whole file
thrash the page cache. Instead we keep several small blocks in memory (each read
sequentially from a random position) and draw each batch from a random block.
This keeps both I/O sequential and the data mix uniform, avoiding slow
domain drift inside one huge contiguous block.
"""
from __future__ import annotations

import numpy as np
import torch


class TokenDataset:
    def __init__(self, root: str, seq_len: int, block_tokens: int = 16_000_000,
                 block_shuffle: bool = True, block_mix: int = 4):
        self.seq_len = seq_len
        self.path = f"{root}/train.bin"
        self.train = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.val = np.memmap(f"{root}/val.bin", dtype=np.uint16, mode="r")
        self.block = block_tokens
        self.block_shuffle = block_shuffle
        self.k = max(1, block_mix)
        self.bufs: list = [None] * self.k
        self.offs = [0] * self.k
        self.n_blocks = max(1, len(self.train) // self.block)
        self.order = np.random.permutation(self.n_blocks)
        self.ptr = 0

    def _next_block_pos(self) -> int:
        if self.block_shuffle:
            if self.ptr >= len(self.order):
                self.order = np.random.permutation(self.n_blocks)
                self.ptr = 0
            pos = int(self.order[self.ptr]) * self.block
            self.ptr += 1
            return pos
        pos = int(np.random.randint(0, max(len(self.train) - self.block, 1), dtype=np.int64))
        return pos

    def _refill(self, i: int) -> None:
        pos = self._next_block_pos()
        n = min(self.block, len(self.train) - pos)
        if n < self.seq_len + 2:
            pos = 0
            n = min(self.block, len(self.train))
        self.bufs[i] = np.fromfile(self.path, dtype=np.uint16, count=n, offset=pos * 2)
        self.offs[i] = 0

    def get_batch(self, batch_size: int, split: str = "train", device: str = "cuda"):
        if split != "train":
            return self._batch_from(self.val, batch_size, device)
        need = batch_size * self.seq_len + 1
        # pick a random block that still has enough room, refill if needed
        idxs = np.random.permutation(self.k)
        slot = None
        for i in idxs:
            b = self.bufs[i]
            if b is not None and self.offs[i] + need <= len(b):
                slot = i
                break
        if slot is None:
            slot = int(idxs[0])
            self._refill(slot)
        x, y = self._batch_from(self.bufs[slot], batch_size, device)
        self.offs[slot] += need
        return x, y

    def _batch_from(self, src, batch_size: int, device: str):
        max_start = len(src) - self.seq_len - 1
        if max_start <= 0:
            raise ValueError(f"split too small: {len(src)} tokens")
        ix = np.random.randint(0, max_start, size=batch_size, dtype=np.int64)
        x = np.stack([src[i : i + self.seq_len] for i in ix])
        y = np.stack([src[i + 1 : i + 1 + self.seq_len] for i in ix])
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
