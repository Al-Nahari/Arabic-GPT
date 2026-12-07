"""arabic_gpt.tokenization — مُرمِّز Byte-Level BPE عربي + تجميع الرموز في شظايا ثنائية."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from .config import ProjectConfig

SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"] + \
                 [f"<|reserved_{i}|>" for i in range(10)]
EOS_TOKEN = "<|endoftext|>"
# نمط شبيه بـ GPT-2 لكنه يحافظ على التشكيلات (\p{M}) داخل الكلمة ويُلصق المسافة السابقة بالكلمة
SPLIT_PATTERN = r" ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+"


def token_dtype(vocab_size: int):
    return np.uint16 if vocab_size <= 65_536 else np.uint32


def padded_vocab(vocab_size: int, multiple: int = 64) -> int:
    return multiple * ((vocab_size + multiple - 1) // multiple)


def iter_tokenizer_corpus(cfg: ProjectConfig, max_chars: int):
    """عينة من نصوص *التدريب فقط*، بنسب المصادر نفسها (على مستوى الأحرف)."""
    srcs = [s for s in cfg.sources if (cfg.clean_dir / s.name).exists()]
    wsum = sum(s.weight for s in srcs) or 1.0
    for s in srcs:
        budget = max_chars * s.weight / wsum
        used = 0
        for shard in sorted((cfg.clean_dir / s.name).glob("shard-*.parquet")):
            pf = pq.ParquetFile(shard)
            for batch in pf.iter_batches(batch_size=2048, columns=["text", "split"]):
                mask = pc.equal(batch.column("split"), "train")
                texts = batch.column("text").filter(mask).to_pylist()
                for t in texts:
                    yield t
                    used += len(t)
                    if used >= budget:
                        break
                if used >= budget:
                    break
            if used >= budget:
                break


def build_empty_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def train_tokenizer(cfg: ProjectConfig, verbose: bool = True) -> Tokenizer:
    tcfg = cfg.tok
    tok = build_empty_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=tcfg.vocab_size, min_frequency=tcfg.min_frequency, special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=verbose)
    t0 = time.time()
    tok.train_from_iterator(iter_tokenizer_corpus(cfg, tcfg.train_chars), trainer=trainer)
    cfg.art_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.art_dir / "tokenizer.json"
    tok.save(str(path))
    meta = {
        "vocab_size": tok.get_vocab_size(), "eos_id": tok.token_to_id(EOS_TOKEN),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "train_chars": tcfg.train_chars,
        "train_seconds": round(time.time() - t0, 1),
    }
    (cfg.art_dir / "tokenizer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if verbose:
        print(f"المُرمِّز: {meta['vocab_size']:,} رمزًا | EOS={meta['eos_id']} | {meta['train_seconds']}s")
    return tok


def load_tokenizer(cfg: ProjectConfig) -> Tokenizer:
    return Tokenizer.from_file(str(cfg.art_dir / "tokenizer.json"))


def tokenizer_report(tok: Tokenizer, texts: list[str]) -> dict:
    """مقاييس الكفاءة: كلما قلّت الرموز لكل كلمة زادت كفاءة السياق."""
    enc = tok.encode_batch(texts)
    n_tok = sum(len(e.ids) for e in enc)
    n_words = sum(len(t.split()) for t in texts)
    n_chars = sum(len(t) for t in texts)
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    byte_tokens = 0
    for e in enc:                                    # رموز أحادية البايت = إشارة تشظٍّ سيئ
        byte_tokens += sum(1 for t in e.tokens if len(t.replace("Ġ", "").encode("utf-8", "ignore")) <= 1)
    return {
        "tokens_per_word": round(n_tok / max(1, n_words), 3), "chars_per_token": round(n_chars / max(1, n_tok), 3),
        "bytes_per_token": round(n_bytes / max(1, n_tok), 3), "single_char_token_%": round(100 * byte_tokens / max(1, n_tok), 2),
        "n_tokens": n_tok, "n_words": n_words,
    }


# ----------------------------------------------------------------------------
# التجميع في شظايا ثنائية
# ----------------------------------------------------------------------------
class ShardWriter:
    """يكتب الرموز في ملفات .bin متتابعة (~shard_tokens لكل ملف) ويسجّل فهرسًا بالإحصاءات."""

    def __init__(self, out_dir: Path, shard_tokens: int, dtype):
        self.dir, self.shard_tokens, self.dtype = Path(out_dir), shard_tokens, dtype
        self.dir.mkdir(parents=True, exist_ok=True)
        self.buf, self.buf_tokens, self.buf_docs, self.buf_bytes = [], 0, 0, 0
        self.shards, self.total_tokens, self.total_docs, self.total_bytes = [], 0, 0, 0

    def add(self, ids: np.ndarray, n_bytes: int):
        self.buf.append(ids)
        self.buf_tokens += len(ids); self.buf_docs += 1; self.buf_bytes += n_bytes
        if self.buf_tokens >= self.shard_tokens:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        arr = np.concatenate(self.buf).astype(self.dtype, copy=False)
        name = f"part-{len(self.shards):05d}.bin"
        tmp = self.dir / (name + ".tmp")
        arr.tofile(tmp)
        os.replace(tmp, self.dir / name)
        self.shards.append({"file": name, "tokens": int(arr.size), "docs": self.buf_docs, "bytes": self.buf_bytes})
        self.total_tokens += int(arr.size); self.total_docs += self.buf_docs; self.total_bytes += self.buf_bytes
        self.buf, self.buf_tokens, self.buf_docs, self.buf_bytes = [], 0, 0, 0

    def close(self, extra: dict | None = None):
        self.flush()
        idx = {"dtype": np.dtype(self.dtype).name, "tokens": self.total_tokens, "docs": self.total_docs,
               "bytes": self.total_bytes, "shards": self.shards, "done": True}
        idx.update(extra or {})
        (self.dir / "index.json").write_text(json.dumps(idx, indent=2), encoding="utf-8")
        return idx


def pack_tokens(cfg: ProjectConfig, tok: Tokenizer, overwrite: bool = False, verbose: bool = True) -> dict:
    """clean/*.parquet → tokens/<split>/<source>/part-*.bin  (EOS قبل كل وثيقة). استئناف على مستوى المصدر."""
    from tqdm.auto import tqdm
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    eos = tok.token_to_id(EOS_TOKEN)
    dtype = token_dtype(tok.get_vocab_size())
    summary = {}
    srcs = [s for s in cfg.sources if (cfg.clean_dir / s.name).exists()]
    for s in srcs:
        outs = {sp: cfg.tokens_dir / sp / s.name for sp in ("train", "val", "test")}
        if not overwrite and all((d / "index.json").exists() for d in outs.values()):
            if verbose:
                print(f"[pack] {s.name}: موجود — تخطي")
            continue
        writers = {sp: ShardWriter(d, cfg.tok.shard_tokens, dtype) for sp, d in outs.items()}
        shards = sorted((cfg.clean_dir / s.name).glob("shard-*.parquet"))
        for shard in tqdm(shards, desc=f"pack {s.name}", disable=not verbose):
            pf = pq.ParquetFile(shard)
            for batch in pf.iter_batches(batch_size=1024, columns=["text", "split", "bytes"]):
                texts = batch.column("text").to_pylist()
                splits = batch.column("split").to_pylist()
                nbytes = batch.column("bytes").to_pylist()
                for e, sp, nb in zip(tok.encode_batch(texts), splits, nbytes):
                    ids = np.empty(len(e.ids) + 1, dtype=np.int64)
                    ids[0] = eos
                    ids[1:] = e.ids
                    writers[sp].add(ids, nb)
        summary[s.name] = {sp: w.close({"source": s.name}) for sp, w in writers.items()}
    return summary


def token_stats(cfg: ProjectConfig):
    import pandas as pd
    rows = []
    for sp in ("train", "val", "test"):
        base = cfg.tokens_dir / sp
        if not base.exists():
            continue
        for d in sorted(base.iterdir()):
            f = d / "index.json"
            if f.exists():
                idx = json.loads(f.read_text())
                rows.append({"split": sp, "source": d.name, "docs": idx["docs"],
                             "M_tokens": round(idx["tokens"] / 1e6, 2), "shards": len(idx["shards"]),
                             "bytes_per_token": round(idx["bytes"] / max(1, idx["tokens"]), 3)})
    return pd.DataFrame(rows)