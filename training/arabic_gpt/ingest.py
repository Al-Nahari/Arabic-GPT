"""arabic_gpt.ingest — جمع متدفق قابل للاستئناف: بث → تنظيف → ترشيح → إزالة تكرار → شظايا Parquet."""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .arabic_text import process_document
from .config import ProjectConfig, SourceSpec, QualityConfig
from .sources import open_stream, row_to_tuple

# ----------------------------------------------------------------------------
# عمال المعالجة (على مستوى الوحدة كي تعمل مع fork وspawn)
# ----------------------------------------------------------------------------
_Q: QualityConfig | None = None


def _init_worker(q: QualityConfig):
    global _Q
    _Q = q


def _work_chunk(rows):
    return [process_document(t, _Q, s, u) for (t, u, s) in rows]


def assign_split(h: int, val_fraction: float) -> str:
    """تقسيم ثابت على مستوى الوثيقة من بصمة النص: لا يتغير بين التشغيلات ولا يسمح بالتسرب."""
    u = ((h & 0xFFFFFFFFFFFFFFFF) >> 11) / float(1 << 53)
    if u < val_fraction:
        return "val"
    if u < 2 * val_fraction:
        return "test"
    return "train"


# ----------------------------------------------------------------------------
# الحالة والشظايا
# ----------------------------------------------------------------------------
def _new_state() -> dict:
    return {"chars": 0, "bytes": 0, "docs": 0, "seen_rows": 0, "shard_idx": 0, "rejects": {},
            "ds_state": None, "exhausted": False, "error": "", "updated": ""}


def read_state(cfg: ProjectConfig, spec: SourceSpec) -> dict:
    p = cfg.raw_dir / spec.name / "state.json"
    if p.exists():
        try:
            st = _new_state()
            st.update(json.loads(p.read_text(encoding="utf-8")))
            return st
        except Exception:
            pass
    return _new_state()


def _save_state(sdir: Path, state: dict):
    state["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = sdir / "state.json.tmp"
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, sdir / "state.json")


def _write_shard(path: Path, docs: list, source: str):
    n = len(docs)
    table = pa.table({
        "text": pa.array([d["text"] for d in docs], pa.string()),
        "url": pa.array([d["url"] for d in docs], pa.string()),
        "hash": pa.array([d["hash"] for d in docs], pa.int64()),
        "split": pa.array([d["split"] for d in docs], pa.string()),
        "chars": pa.array([d["chars"] for d in docs], pa.int32()),
        "bytes": pa.array([d["bytes"] for d in docs], pa.int32()),
        "words": pa.array([d["words"] for d in docs], pa.int32()),
        "source": pa.array([source] * n, pa.string()),
    })
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, str(tmp), compression="zstd", compression_level=3, row_group_size=10_000)
    os.replace(tmp, path)


def _load_seen_hashes(sdir: Path) -> set:
    seen = set()
    for p in sorted(sdir.glob("shard-*.parquet")):
        seen.update(pq.read_table(p, columns=["hash"]).column(0).to_pylist())
    return seen


# ----------------------------------------------------------------------------
# جمع مصدر واحد
# ----------------------------------------------------------------------------
def ingest_source(cfg: ProjectConfig, spec: SourceSpec, quota_chars: int, token: str | None = None,
                  verbose: bool = True) -> dict:
    from tqdm.auto import tqdm
    sdir = cfg.raw_dir / spec.name
    sdir.mkdir(parents=True, exist_ok=True)
    state = read_state(cfg, spec)
    if state["exhausted"] or state["chars"] >= quota_chars:
        return state

    icfg = cfg.ingest
    workers = icfg.num_workers or os.cpu_count() or 1
    seen = _load_seen_hashes(sdir)
    pend_docs, pend_hashes, pend_rejects = [], set(), Counter()
    pend = {"chars": 0, "bytes": 0, "rows": 0}
    pbar = tqdm(total=int(quota_chars), initial=int(state["chars"]), unit="chr", unit_scale=True,
                desc=spec.name, disable=not verbose)
    pool = ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(cfg.quality,)) if workers > 1 else None
    if pool is None:
        _init_worker(cfg.quality)

    def flush(ds_state):
        nonlocal pend_docs, pend_hashes, pend_rejects, pend, seen
        if pend_docs:
            _write_shard(sdir / f"shard-{state['shard_idx']:05d}.parquet", pend_docs, spec.name)
            state["shard_idx"] += 1
        state["chars"] += pend["chars"]; state["bytes"] += pend["bytes"]
        state["docs"] += len(pend_docs); state["seen_rows"] += pend["rows"]
        rej = Counter(state["rejects"]); rej.update(pend_rejects); state["rejects"] = dict(rej)
        state["ds_state"] = ds_state
        seen |= pend_hashes
        pbar.update(pend["chars"])
        pend_docs, pend_hashes, pend_rejects = [], set(), Counter()
        pend = {"chars": 0, "bytes": 0, "rows": 0}
        _save_state(sdir, state)

    def rollback():
        nonlocal pend_docs, pend_hashes, pend_rejects, pend
        pend_docs, pend_hashes, pend_rejects = [], set(), Counter()
        pend = {"chars": 0, "bytes": 0, "rows": 0}

    attempts = 0
    try:
        while True:
            try:
                it, get_state = open_stream(spec, cfg, token, state=state["ds_state"], skip_rows=state["seen_rows"])
                while True:
                    rows = [row_to_tuple(r, spec) for r in islice(it, icfg.batch_rows)]
                    if not rows:
                        flush(get_state())
                        state["exhausted"] = True
                        _save_state(sdir, state)
                        break
                    if pool:
                        step = max(16, len(rows) // (workers * 4))
                        parts = pool.map(_work_chunk, [rows[i:i + step] for i in range(0, len(rows), step)])
                        results = [r for part in parts for r in part]
                    else:
                        results = _work_chunk(rows)
                    pend["rows"] += len(rows)
                    for status, payload in results:
                        if status != "ok":
                            pend_rejects[payload] += 1
                            continue
                        h = payload["hash"]
                        if h in seen or h in pend_hashes:
                            pend_rejects["exact_duplicate"] += 1
                            continue
                        pend_hashes.add(h)
                        payload["split"] = assign_split(h, cfg.val_fraction)
                        pend_docs.append(payload)
                        pend["chars"] += payload["chars"]; pend["bytes"] += payload["bytes"]
                    quota_hit = state["chars"] + pend["chars"] >= quota_chars
                    if quota_hit or len(pend_docs) >= icfg.shard_docs or pend["chars"] >= icfg.shard_chars:
                        flush(get_state())
                    if quota_hit:
                        break
                break
            except KeyboardInterrupt:
                rollback()
                raise
            except Exception as e:
                attempts += 1
                rollback()
                state["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                _save_state(sdir, state)
                if attempts > icfg.max_retries:
                    raise
                wait = min(120, 2 ** attempts)
                print(f"[{spec.name}] خطأ ({state['error']}) — محاولة {attempts}/{icfg.max_retries} بعد {wait}s")
                time.sleep(wait)
                state = read_state(cfg, spec)       # نعود إلى آخر نقطة محفوظة
        state["error"] = ""
        _save_state(sdir, state)
    finally:
        if pool:
            pool.shutdown(wait=False, cancel_futures=True)
        pbar.close()
    return state


# ----------------------------------------------------------------------------
# جمع كل المصادر
# ----------------------------------------------------------------------------
def ingest_all(cfg: ProjectConfig, token: str | None = None, max_rounds: int = 3, verbose: bool = True) -> dict:
    cfg.make_dirs()
    specs = sorted(cfg.active_sources(), key=lambda s: (s.priority, s.name))
    if not specs:
        raise RuntimeError("لا توجد مصادر مفعّلة.")
    target = cfg.collect_tokens * cfg.ingest.chars_per_token_est
    wsum = sum(s.weight for s in specs)
    quotas = {s.name: target * s.weight / wsum for s in specs}
    failed = {}
    for rnd in range(max_rounds):
        for s in specs:
            if s.name in failed:
                continue
            st = read_state(cfg, s)
            if st["exhausted"] or st["chars"] >= quotas[s.name]:
                continue
            if verbose:
                print(f"\n=== جولة {rnd + 1}: {s.name} — الحصة {quotas[s.name] / 1e6:,.0f}M حرف ===")
            try:
                ingest_source(cfg, s, quotas[s.name], token, verbose)
            except Exception as e:
                failed[s.name] = f"{type(e).__name__}: {str(e)[:200]}"
                print(f"[{s.name}] فشل: {failed[s.name]} — سنكمل بقية المصادر.")
        states = {s.name: read_state(cfg, s) for s in specs}
        collected = sum(st["chars"] for st in states.values())
        shortfall = target - collected
        if verbose:
            print(f"\nالمجموع: {collected / 1e6:,.0f}M حرف من الهدف {target / 1e6:,.0f}M")
        if shortfall < 0.03 * target:
            break
        live = [s for s in specs if s.name not in failed and not states[s.name]["exhausted"]]
        if not live:
            print("كل المصادر المتاحة استُنفدت أو فشلت؛ سنكتفي بما جُمع.")
            break
        lw = sum(s.weight for s in live)
        for s in live:                                   # نوزع العجز على المصادر التي ما زال فيها بقية
            quotas[s.name] = states[s.name]["chars"] + shortfall * s.weight / lw
    return {"failed": failed, "collected_chars": collected}


def raw_summary(cfg: ProjectConfig):
    import pandas as pd
    rows = []
    for s in cfg.sources:
        if not (cfg.raw_dir / s.name).exists():
            continue
        st = read_state(cfg, s)
        rej = sorted(st["rejects"].items(), key=lambda kv: -kv[1])[:3]
        rows.append({
            "source": s.name, "docs": st["docs"], "M_chars": round(st["chars"] / 1e6, 1),
            "est_M_tokens": round(st["chars"] / cfg.ingest.chars_per_token_est / 1e6, 1),
            "GB_utf8": round(st["bytes"] / 1e9, 3), "rows_read": st["seen_rows"],
            "accept_%": round(100 * st["docs"] / max(1, st["seen_rows"]), 1),
            "exhausted": st["exhausted"], "top_rejects": dict(rej), "error": st["error"][:60],
        })
    return pd.DataFrame(rows)