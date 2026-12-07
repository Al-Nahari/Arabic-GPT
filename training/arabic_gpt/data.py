"""arabic_gpt.data — أخذ عينات من شظايا الرموز بأوزان مصادر قابلة للتعديل وقت التدريب."""
from __future__ import annotations

import json
import queue
import threading
from pathlib import Path

import numpy as np
import torch


class SourceTokens:
    """رموز مصدر واحد في split واحد: قائمة memmap بأحجامها."""

    def __init__(self, folder: Path, min_len: int):
        idx = json.loads((folder / "index.json").read_text())
        self.name = folder.name
        self.dtype = np.dtype(idx["dtype"])
        self.tokens = idx["tokens"]
        self.bytes = idx["bytes"]
        self.bytes_per_token = idx["bytes"] / max(1, idx["tokens"])
        self.files = [folder / s["file"] for s in idx["shards"] if s["tokens"] > min_len]
        self.sizes = np.array([s["tokens"] for s in idx["shards"] if s["tokens"] > min_len], dtype=np.int64)
        self._mm: dict[int, np.memmap] = {}

    @property
    def usable_tokens(self) -> int:
        return int(self.sizes.sum()) if len(self.sizes) else 0

    def mm(self, i: int) -> np.memmap:
        m = self._mm.get(i)
        if m is None:
            m = np.memmap(self.files[i], dtype=self.dtype, mode="r")
            self._mm[i] = m
        return m


def discover(tokens_dir: Path, split: str, block_size: int) -> dict[str, SourceTokens]:
    out = {}
    base = Path(tokens_dir) / split
    if not base.exists():
        return out
    for d in sorted(base.iterdir()):
        if (d / "index.json").exists():
            st = SourceTokens(d, block_size + 2)
            if st.usable_tokens > 0:
                out[st.name] = st
    return out


class TokenSampler:
    """يسحب نوافذ عشوائية بطول block_size+1: يختار المصدر ∝ الوزن، ثم الشظية ∝ حجمها، ثم موضعًا منتظمًا."""

    def __init__(self, tokens_dir, split: str, block_size: int, weights: dict[str, float] | None = None,
                 seed: int = 0, rank: int = 0):
        self.block = block_size
        self.sources = discover(tokens_dir, split, block_size)
        if not self.sources:
            raise FileNotFoundError(f"لا توجد شظايا رموز لـ {split} في {tokens_dir}")
        names = list(self.sources)
        w = np.array([max(0.0, (weights or {}).get(n, 1.0)) for n in names], dtype=np.float64)
        if w.sum() <= 0:
            w = np.ones(len(names))
        self.names = names
        self.p = w / w.sum()
        self.rng = np.random.Generator(np.random.PCG64(seed * 1000 + rank))

    def epochs_table(self, total_tokens: float):
        """كم مرة سيُمر على كل مصدر خلال total_tokens رمز (تحذير: >4 مرات يضر عادةً)."""
        rows = []
        for n, p in zip(self.names, self.p):
            used = total_tokens * p
            rows.append({"source": n, "share_%": round(100 * p, 2), "available_M": round(self.sources[n].usable_tokens / 1e6, 1),
                         "needed_M": round(used / 1e6, 1), "epochs": round(used / max(1, self.sources[n].usable_tokens), 2)})
        return rows

    def sample(self, batch_size: int):
        T = self.block
        x = np.empty((batch_size, T), dtype=np.int64)
        y = np.empty((batch_size, T), dtype=np.int64)
        which = self.rng.choice(len(self.names), size=batch_size, p=self.p)
        for i, si in enumerate(which):
            src = self.sources[self.names[si]]
            if len(src.sizes) == 1:
                sh = 0
            else:
                sh = int(self.rng.choice(len(src.sizes), p=src.sizes / src.sizes.sum()))
            mm = src.mm(sh)
            off = int(self.rng.integers(0, len(mm) - T - 1))
            chunk = np.asarray(mm[off:off + T + 1], dtype=np.int64)
            x[i] = chunk[:-1]
            y[i] = chunk[1:]
        return x, y

    # حالة الاستئناف
    def state(self):
        return self.rng.bit_generator.state

    def load_state(self, s):
        self.rng.bit_generator.state = s


class Prefetcher:
    """خيط خلفي يجهّز الدفعات التالية (ويثبّتها في الذاكرة) كي لا تنتظر GPU القرص."""

    def __init__(self, sampler: TokenSampler, batch_size: int, device: str, depth: int = 4):
        self.sampler, self.bs, self.device = sampler, batch_size, device
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self._stop = False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        pin = self.device.startswith("cuda")
        while not self._stop:
            try:
                x, y = self.sampler.sample(self.bs)
                x, y = torch.from_numpy(x), torch.from_numpy(y)
                if pin:
                    x, y = x.pin_memory(), y.pin_memory()
                self.q.put((x, y))
            except Exception as e:                      # نمرر الخطأ للخيط الرئيسي
                self.q.put(e)
                return

    def next(self):
        item = self.q.get()
        if isinstance(item, Exception):
            raise item
        x, y = item
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)

    def close(self):
        self._stop = True
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass


def eval_windows(src: SourceTokens, block_size: int, max_tokens: int):
    """نوافذ ثابتة غير متداخلة (حتمية) من شظايا التحقق؛ تُعطي نفس المقارنة في كل مرة."""
    T = block_size
    wins, total = [], 0
    for fi in range(len(src.sizes)):
        mm = src.mm(fi)
        n = (len(mm) - 1) // T
        for k in range(n):
            wins.append((fi, k * T))
            total += T
            if total >= max_tokens:
                return wins
    return wins


def load_window(src: SourceTokens, fi: int, off: int, block_size: int):
    mm = src.mm(fi)
    chunk = np.asarray(mm[off:off + block_size + 1], dtype=np.int64)
    return chunk[:-1], chunk[1:]