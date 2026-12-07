"""arabic_gpt.sources — فتح المصادر (Hugging Face streaming أو ملفات محلية) وفحصها قبل الجمع."""
from __future__ import annotations

import glob
import itertools
import json
import time
from collections import Counter
from pathlib import Path
from typing import Iterator, Optional

from .config import ProjectConfig, SourceSpec

TEXT_FALLBACK_KEYS = ("text", "content", "raw_content", "article", "body")


def row_to_tuple(row: dict, spec: SourceSpec):
    """(text, url, language_score) من سجل المصدر."""
    text = row.get(spec.text_key)
    if not isinstance(text, str) or not text:
        for k in TEXT_FALLBACK_KEYS:
            v = row.get(k)
            if isinstance(v, str) and v:
                text = v
                break
        else:
            text = ""
    url = row.get(spec.url_key) if spec.url_key else None
    score = row.get("language_score")
    return text, (url if isinstance(url, str) else None), (float(score) if isinstance(score, (int, float)) else None)


# ----------------------------------------------------------------------------
# ملفات محلية
# ----------------------------------------------------------------------------
def iter_local(spec: SourceSpec, cfg: ProjectConfig, chunk_chars: int = 4000) -> Iterator[dict]:
    pattern = str(cfg.root / spec.path)
    for fp in sorted(glob.glob(pattern, recursive=True)):
        p = Path(fp)
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        try:
            if suf in (".jsonl", ".json"):
                with open(p, encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                obj = json.loads(line)
                            except Exception:
                                continue
                            if isinstance(obj, dict):
                                obj.setdefault("url", str(p))
                                yield obj
            elif suf in (".txt", ".md"):
                buf, size = [], 0
                for para in p.read_text(encoding="utf-8", errors="ignore").split("\n\n"):
                    buf.append(para)
                    size += len(para)
                    if size >= chunk_chars:
                        yield {"text": "\n\n".join(buf), "url": str(p)}
                        buf, size = [], 0
                if buf:
                    yield {"text": "\n\n".join(buf), "url": str(p)}
            elif suf == ".csv":
                import pandas as pd
                for chunk in pd.read_csv(p, chunksize=50_000, dtype=str, on_bad_lines="skip"):
                    col = spec.text_key if spec.text_key in chunk.columns else chunk.columns[0]
                    for t in chunk[col].dropna():
                        yield {"text": t, "url": str(p)}
            elif suf == ".parquet":
                import pyarrow.parquet as pq
                for batch in pq.ParquetFile(p).iter_batches(batch_size=2048):
                    d = batch.to_pydict()
                    key = spec.text_key if spec.text_key in d else next(iter(d))
                    for t in d[key]:
                        yield {"text": t, "url": str(p)}
        except Exception as e:                      # ملف تالف لا يوقف المشروع
            print(f"[local] تخطي {p.name}: {type(e).__name__}: {e}")


# ----------------------------------------------------------------------------
# فتح مصدر
# ----------------------------------------------------------------------------
def open_stream(spec: SourceSpec, cfg: ProjectConfig, token: Optional[str] = None, state: Optional[dict] = None,
                skip_rows: int = 0, shuffle_buffer: Optional[int] = None):
    """يعيد (iterator, get_state). get_state() تعيد حالة الاستئناف أو None."""
    if spec.kind == "local":
        it = iter_local(spec, cfg)
        if skip_rows:
            it = itertools.islice(it, skip_rows, None)
        return it, (lambda: None)

    from datasets import load_dataset
    args = (spec.repo, spec.config) if spec.config else (spec.repo,)
    kwargs = dict(split=spec.split, streaming=True)
    if spec.data_files:
        kwargs["data_files"] = spec.data_files
    if token:
        kwargs["token"] = token
    ds = load_dataset(*args, **kwargs)
    buf = cfg.ingest.shuffle_buffer if shuffle_buffer is None else shuffle_buffer
    if buf:
        ds = ds.shuffle(seed=cfg.ingest.seed, buffer_size=buf)   # يخلط ترتيب الشظايا + مخزنًا مؤقتًا
    resumed = False
    if state is not None and hasattr(ds, "load_state_dict"):
        try:
            ds.load_state_dict(state)
            resumed = True
        except Exception as e:
            print(f"[{spec.name}] تعذر استعادة حالة البث ({type(e).__name__}); سنتخطى {skip_rows:,} سجلًا.")
    if not resumed and skip_rows:
        ds = ds.skip(skip_rows)
    get_state = ds.state_dict if hasattr(ds, "state_dict") else (lambda: None)
    return iter(ds), get_state


# ----------------------------------------------------------------------------
# فحص المصادر قبل الجمع الكبير
# ----------------------------------------------------------------------------
def _classify_error(e: Exception) -> str:
    msg = f"{type(e).__name__}: {e}".lower()
    if any(k in msg for k in ("401", "403", "gated", "restricted", "must be authenticated", "access to dataset")):
        return "gated"
    if any(k in msg for k in ("404", "not found", "doesn't exist", "couldn't find", "does not exist")):
        return "not_found"
    return "error"


def probe_source(spec: SourceSpec, cfg: ProjectConfig, token: Optional[str] = None, n: int = 200) -> dict:
    """يقرأ n سجلًا ويقيس: الحقول، متوسط الطول، نسبة القبول، وسرعة المعالجة (سجل/ثانية)."""
    from .arabic_text import process_document
    out = {"name": spec.name, "status": "ok", "keys": [], "rows": 0, "mean_chars": 0, "accept_rate": 0.0,
           "rows_per_sec": 0.0, "mb_per_sec": 0.0, "top_rejects": {}, "sample": "", "error": ""}
    t0 = time.time()
    try:
        it, _ = open_stream(spec, cfg, token, shuffle_buffer=0)
        rows = list(itertools.islice(it, n))
    except Exception as e:
        out.update(status=_classify_error(e), error=f"{type(e).__name__}: {str(e)[:300]}")
        return out
    t_read = time.time() - t0
    if not rows:
        out.update(status="empty")
        return out
    out["keys"] = sorted(rows[0].keys())
    rej, ok, tot_chars = Counter(), 0, 0
    t1 = time.time()
    for r in rows:
        text, url, score = row_to_tuple(r, spec)
        tot_chars += len(text)
        st, payload = process_document(text, cfg.quality, score, url)
        if st == "ok":
            ok += 1
            if not out["sample"]:
                out["sample"] = payload["text"][:160].replace("\n", " ")
        else:
            rej[payload] += 1
    t_proc = time.time() - t1
    out.update(rows=len(rows), mean_chars=int(tot_chars / len(rows)), accept_rate=round(ok / len(rows), 3),
               top_rejects=dict(rej.most_common(4)),
               rows_per_sec=round(len(rows) / max(1e-9, t_read + t_proc), 1),
               mb_per_sec=round(tot_chars / 1e6 / max(1e-9, t_read + t_proc), 2))
    return out