"""arabic_gpt.dedup — إزالة شبه التكرار عبر المصادر (MinHash + LSH بالتجميع في نطاقات)."""
from __future__ import annotations

import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .config import ProjectConfig, DedupConfig

_PRIME = np.uint64(0x100000001B3)          # ثابت FNV-1a 64 بت
_MIX = np.uint64(0x9E3779B97F4A7C15)


def lsh_threshold(bands: int, rows: int) -> float:
    return (1.0 / bands) ** (1.0 / rows)


def _params(cfg: DedupConfig):
    rng = np.random.default_rng(cfg.seed)
    a = rng.integers(1, 2**63, size=cfg.num_perm, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, 2**63, size=cfg.num_perm, dtype=np.uint64)
    return a, b


def minhash_bands(text: str, cfg: DedupConfig, a: np.ndarray, b: np.ndarray):
    """يعيد (band_hashes[bands] أو None إن كانت الوثيقة أقصر من نافذة بصمة واحدة)."""
    words = text.split()[: cfg.max_words]
    k = cfg.shingle
    if len(words) < k:
        return None
    wh = np.fromiter((zlib.crc32(w.encode("utf-8")) for w in words), dtype=np.uint64, count=len(words))
    m = len(words) - k + 1
    with np.errstate(over="ignore"):
        h = np.zeros(m, dtype=np.uint64)
        for j in range(k):                                  # بصمة كل نافذة k كلمات
            h = (h ^ wh[j:j + m]) * _PRIME
        sig = np.full(cfg.num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
        for s in range(0, m, 4096):                          # نقسّم لحماية الذاكرة في الوثائق الطويلة
            hc = h[s:s + 4096]
            perm = hc[None, :] * a[:, None] + b[:, None]
            sig = np.minimum(sig, perm.min(axis=1))
        rows = cfg.num_perm // cfg.bands
        mat = sig[: cfg.bands * rows].reshape(cfg.bands, rows)
        bh = np.zeros(cfg.bands, dtype=np.uint64)
        for r in range(rows):
            bh = (bh ^ mat[:, r]) * _PRIME + _MIX
    return bh


def _fingerprint(cfg: DedupConfig) -> str:
    return f"p{cfg.num_perm}b{cfg.bands}k{cfg.shingle}w{cfg.max_words}s{cfg.seed}"


def _sig_task(args):
    shard_path, cache_path, cfg = args
    cache = Path(cache_path)
    if cache.exists():
        z = np.load(cache)
        return z["bands"], z["valid"]
    a, b = _params(cfg)
    pf = pq.ParquetFile(shard_path)
    bands_list, valid_list = [], []
    for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
        for t in batch.column(0).to_pylist():
            bh = minhash_bands(t, cfg, a, b)
            if bh is None:
                bands_list.append(np.zeros(cfg.bands, np.uint64)); valid_list.append(False)
            else:
                bands_list.append(bh); valid_list.append(True)
    bands = np.stack(bands_list) if bands_list else np.zeros((0, cfg.bands), np.uint64)
    valid = np.asarray(valid_list, dtype=bool)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, bands=bands, valid=valid)
    return bands, valid


def find_duplicates(bands: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """dup[i]=True إن شارك المستند i دلوًا (نطاقًا) مع مستند سابق له. الأول في كل دلو يبقى."""
    n, nb = bands.shape
    dup = np.zeros(n, dtype=bool)
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return dup
    for b in range(nb):
        col = bands[idx, b]
        order = np.argsort(col, kind="stable")             # الاستقرار ⇒ أقدم مستند يسبق
        sc = col[order]
        same = np.zeros(sc.size, dtype=bool)
        same[1:] = sc[1:] == sc[:-1]
        dup[idx[order[same]]] = True
    return dup


def _filter_task(args):
    shard_path, out_path, keep = args
    t = pq.read_table(shard_path)
    keep_arr = pa.array(keep)
    t2 = t.filter(keep_arr)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if t2.num_rows:
        pq.write_table(t2, out_path, compression="zstd", compression_level=3, row_group_size=10_000)
    elif Path(out_path).exists():
        Path(out_path).unlink()
    return t.num_rows, t2.num_rows


def near_dedup(cfg: ProjectConfig, workers: int | None = None, verbose: bool = True) -> dict:
    """يمر على كل الشظايا في raw/ بترتيب أولوية المصدر، ويكتب النسخة المُنقّاة إلى clean/."""
    import os
    workers = workers or cfg.ingest.num_workers or os.cpu_count() or 1
    dcfg = cfg.dedup
    specs = sorted([s for s in cfg.sources if (cfg.raw_dir / s.name).exists()], key=lambda s: (s.priority, s.name))
    tasks, meta = [], []
    cache_dir = cfg.path("data", "dedup_cache", _fingerprint(dcfg))
    for s in specs:
        for shard in sorted((cfg.raw_dir / s.name).glob("shard-*.parquet")):
            tasks.append((str(shard), str(cache_dir / f"{s.name}__{shard.stem}.npz"), dcfg))
            meta.append((s.name, shard))
    if not tasks:
        raise RuntimeError("لا توجد شظايا في raw/ — شغّل مرحلة الجمع أولًا.")
    t0 = time.time()
    if verbose:
        print(f"[dedup] {len(tasks)} شظية | عتبة LSH التقريبية = {lsh_threshold(dcfg.bands, dcfg.num_perm // dcfg.bands):.2f}")
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            results = list(ex.map(_sig_task, tasks, chunksize=1))
    else:
        results = [_sig_task(t) for t in tasks]
    bands = np.concatenate([r[0] for r in results]) if results else np.zeros((0, dcfg.bands), np.uint64)
    valid = np.concatenate([r[1] for r in results])
    sizes = [len(r[1]) for r in results]
    dup = find_duplicates(bands, valid)
    del bands
    if verbose:
        print(f"[dedup] بصمات: {len(dup):,} وثيقة | شبه مكررة: {int(dup.sum()):,} ({dup.mean()*100:.2f}%) | {time.time()-t0:.0f}s")

    # مرحلة الكتابة (نمسح مخرجات التشغيلات السابقة لهذه المصادر أولًا)
    for s in specs:
        for old in (cfg.clean_dir / s.name).glob("shard-*.parquet"):
            old.unlink()
    offs = np.concatenate([[0], np.cumsum(sizes)])
    ftasks = []
    for i, (name, shard) in enumerate(meta):
        keep = ~dup[offs[i]:offs[i + 1]]
        out = cfg.clean_dir / name / shard.name
        ftasks.append((str(shard), str(out), keep))
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            counts = list(ex.map(_filter_task, ftasks, chunksize=1))
    else:
        counts = [_filter_task(t) for t in ftasks]
    report = {}
    for (name, _), (n_in, n_out) in zip(meta, counts):
        r = report.setdefault(name, {"docs_in": 0, "docs_out": 0})
        r["docs_in"] += n_in; r["docs_out"] += n_out
    for r in report.values():
        r["removed_pct"] = round(100 * (1 - r["docs_out"] / max(1, r["docs_in"])), 2)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    (cfg.report_dir / "near_dedup_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report