"""
Arabic GPT end-to-end pipeline for a Colab T4 session.

Stages:
  probe -> ingest -> dedup -> tokenizer -> pack -> manifest -> dryrun -> train -> evaluate -> export -> drive

The pipeline is resumable: completed stages are recorded in pipeline_state.json and
ingest/training/tokenization stages have their own resume logic.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
import warnings
import zipfile
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

BUNDLE = os.environ.get("ARABIC_GPT_BUNDLE", str(Path(__file__).resolve().parent))
if BUNDLE not in sys.path:
    sys.path.insert(0, BUNDLE)

import numpy as np
import pandas as pd
import torch

from arabic_gpt.config import ProjectConfig, compute_budget, make_config
from arabic_gpt.sources import probe_source
from arabic_gpt.ingest import ingest_all, raw_summary, read_state
from arabic_gpt.dedup import near_dedup, lsh_threshold
from arabic_gpt.tokenization import (
    EOS_TOKEN,
    load_tokenizer,
    pack_tokens,
    token_stats,
    tokenizer_report,
    train_tokenizer,
)
from arabic_gpt.data import TokenSampler, discover
from arabic_gpt.model import ArabicGPT
from arabic_gpt.train import train
from arabic_gpt.evaluate import evaluate_all, generate_samples, generation_quality, load_trained


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def log(msg: str = "") -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_state(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def sha256_file(p: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def sample_texts(cfg: ProjectConfig, split: str = "val", per_source: int = 300) -> dict:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    out = {}
    for s in cfg.sources:
        d = cfg.clean_dir / s.name
        if not d.exists():
            continue
        texts = []
        for shard in sorted(d.glob("shard-*.parquet")):
            t = pq.read_table(shard, columns=["text", "split"])
            texts += t.filter(pc.equal(t["split"], split)).column("text").to_pylist()
            if len(texts) >= per_source:
                break
        if texts:
            out[s.name] = texts[:per_source]
    return out


def stage_done(state: dict, name: str) -> bool:
    return bool(state.get(f"{name}_done"))


def mark(state: dict, state_path: Path, name: str, **extra) -> None:
    state[f"{name}_done"] = True
    state[f"{name}_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state.update(extra)
    atomic_json(state_path, state)


# ---------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------
def run(args) -> int:
    workdir = Path(args.workdir)
    cfg = make_config(args.preset, str(workdir))
    cfg.run_name = args.run_name
    cfg.collect_tokens = int(cfg.collect_tokens * args.scale)
    cfg.val_tokens = max(200_000, int(cfg.val_tokens * args.scale))
    cfg.train.train_tokens = int(cfg.train.train_tokens * args.scale)
    cfg.tok.train_chars = min(int(cfg.tok.train_chars), int(args.tokenizer_chars))
    cfg.ingest.num_workers = 0
    cfg.train.compile = False
    # T4/Turing has no native bf16; torch 2.14 reports bf16 as "supported" but
    # emulates it in fp32, which is ~3.7x slower than fp16 on this GPU.
    if args.dtype != "auto":
        cfg.train.dtype = args.dtype
    elif torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
        cfg.train.dtype = "fp16"
    if args.micro_batch:
        cfg.train.micro_batch_size = int(args.micro_batch)

    enable = {
        "wikipedia_ar": True,
        "wikisource_ar": False,
        "fineweb2_arb": True,
        "hplt2_ara": True,
        "culturax_ar": False,   # gated and no HF token
        "arabic101b": True,     # probe may disable it (punctuation-heavy filter rejection)
        "aramix": False,
        "local_files": False,
    }
    for s in cfg.sources:
        s.enabled = enable.get(s.name, s.enabled)

    cfg.make_dirs()
    (cfg.root / "logs").mkdir(parents=True, exist_ok=True)
    cfg.save()
    state_path = cfg.root / "pipeline_state.json"
    state = load_state(state_path)

    n_params = cfg.model.num_params()
    log("=" * 78)
    log(f"Arabic GPT pipeline | preset={cfg.preset} | scale={args.scale} | run={cfg.run_name}")
    log(f"model ~{n_params/1e6:.1f}M params | block={cfg.model.block_size} | vocab={cfg.tok.vocab_size:,}")
    log(f"collect={cfg.collect_tokens/1e6:.1f}M tokens | train={cfg.train.train_tokens/1e6:.1f}M tokens | val={cfg.val_tokens/1e6:.2f}M")
    log(f"workdir={cfg.root} | tokenizer_train_chars={cfg.tok.train_chars/1e6:.1f}M | dtype={cfg.train.dtype}")
    log(f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    log("=" * 78)

    # ---------------- 1. probe ----------------
    if not stage_done(state, "probe"):
        log("[1/10] probing sources ...")
        probes = []
        for s in list(cfg.active_sources()):
            log(f"  probe {s.name} ...")
            t0 = time.time()
            try:
                p = probe_source(s, cfg, os.environ.get("HF_TOKEN"), n=200)
            except Exception as e:
                p = {"name": s.name, "status": "exception", "error": repr(e), "rows": 0,
                     "mean_chars": 0, "accept_rate": 0.0, "rows_per_sec": 0.0, "mb_per_sec": 0.0,
                     "top_rejects": {}, "keys": [], "sample": ""}
            p["seconds"] = round(time.time() - t0, 1)
            probes.append(p)
            ok = p.get("status") == "ok" and p.get("accept_rate", 0.0) >= 0.03
            safe = {k: v for k, v in p.items() if k != "sample"}
            log("  " + json.dumps(safe, ensure_ascii=True, default=str)[:900])
            if not ok:
                s.enabled = False
                log(f"  DISABLED {s.name}: status={p.get('status')} accept={p.get('accept_rate')}")
        cfg.save()
        active = [s.name for s in cfg.active_sources()]
        if not active:
            log("FATAL: no usable sources after probe")
            return 2
        log(f"active sources: {active}")
        wsum = sum(s.weight for s in cfg.active_sources())
        mb_needed = cfg.collect_tokens * cfg.ingest.chars_per_token_est / 1e6
        est_h = 0.0
        for p in probes:
            s = next((x for x in cfg.sources if x.name == p["name"]), None)
            if s and s.enabled and p.get("mb_per_sec", 0) > 0:
                est_h += (mb_needed * s.weight / wsum) / p["mb_per_sec"] / 3600
        state["probes"] = probes
        mark(state, state_path, "probe", estimated_collect_hours=round(est_h, 2))
        log(f"estimated collection time (pessimistic, 1 worker): {est_h:.2f} h")
    else:
        log("[1/10] probe already done")

    # ---------------- 2. ingest ----------------
    if not stage_done(state, "ingest"):
        log("[2/10] collecting data ...")
        t0 = time.time()
        res = ingest_all(cfg, os.environ.get("HF_TOKEN"))
        log(f"ingest finished in {(time.time()-t0)/60:.1f} min | failed={res.get('failed')}")
        summary = raw_summary(cfg)
        log("\n" + summary.to_string(index=False))
        summary.to_csv(cfg.report_dir / "raw_summary.csv", index=False)
        total_chars = int(sum(read_state(cfg, s)["chars"] for s in cfg.sources if (cfg.raw_dir / s.name).exists()))
        if total_chars < 0.1 * cfg.collect_tokens * cfg.ingest.chars_per_token_est:
            log("FATAL: collected less than 10% of the target")
            return 2
        mark(state, state_path, "ingest", collected_chars=total_chars)
    else:
        log("[2/10] ingest already done")

    # ---------------- 3. near dedup ----------------
    if not stage_done(state, "dedup"):
        log("[3/10] MinHash-LSH near dedup ...")
        log(f"LSH threshold ~ {lsh_threshold(cfg.dedup.bands, cfg.dedup.num_perm // cfg.dedup.bands):.3f}")
        t0 = time.time()
        dd = near_dedup(cfg)
        log(f"dedup finished in {(time.time()-t0)/60:.1f} min")
        log(pd.DataFrame(dd).T.to_string())
        atomic_json(cfg.report_dir / "near_dedup_report.json", dd)
        mark(state, state_path, "dedup", dedup=dd)
    else:
        log("[3/10] dedup already done")

    # ---------------- 4. tokenizer ----------------
    tok_path = cfg.art_dir / "tokenizer.json"
    if not stage_done(state, "tokenizer") or not tok_path.exists():
        log("[4/10] training BPE tokenizer ...")
        t0 = time.time()
        tok = train_tokenizer(cfg)
        log(f"tokenizer trained in {(time.time()-t0)/60:.1f} min | vocab={tok.get_vocab_size():,}")
        val_texts = sample_texts(cfg, "val", per_source=300)
        rows = {n: tokenizer_report(tok, t) for n, t in val_texts.items()}
        allt = [x for t in val_texts.values() for x in t]
        rows["ALL"] = tokenizer_report(tok, allt)
        log(pd.DataFrame(rows).T.to_string())
        # round-trip sanity
        for s in ["تقنيات معالجة اللغة الطبيعية تساعد الحاسوب على تحليل النصوص العربية.",
                  "اللُّغَةُ العَرَبِيَّةُ ١٢٣ and English 456 😀\nسطر جديد\n\nفقرة جديدة"]:
            assert tok.decode(tok.encode(s).ids) == s, "tokenizer round-trip failed"
        measured_cpt = float(rows["ALL"]["chars_per_token"])
        have_chars = sum(read_state(cfg, s)["chars"] for s in cfg.sources if (cfg.raw_dir / s.name).exists())
        cfg.ingest.chars_per_token_est = measured_cpt
        cfg.save()
        log(f"chars/token measured = {measured_cpt:.3f}; available ~{have_chars/measured_cpt/1e9:.3f}B tokens before dedup")
        mark(state, state_path, "tokenizer", chars_per_token=measured_cpt, vocab=tok.get_vocab_size())
    else:
        log("[4/10] tokenizer already done")
        tok = load_tokenizer(cfg)

    # ---------------- 5. pack tokens ----------------
    if not stage_done(state, "pack"):
        log("[5/10] encoding documents into uint16 token shards ...")
        t0 = time.time()
        pack_tokens(cfg, tok)
        log(f"pack finished in {(time.time()-t0)/60:.1f} min")
        ts = token_stats(cfg)
        log("\n" + ts.to_string(index=False))
        ts.to_csv(cfg.report_dir / "token_stats.csv", index=False)
        mark(state, state_path, "pack", token_stats=ts.to_dict(orient="records"))
    else:
        log("[5/10] pack already done")
        ts = token_stats(cfg)

    # safety checks
    log("[5b] safety checks ...")
    tr = discover(cfg.tokens_dir, "train", cfg.model.block_size)
    eos_id = tok.token_to_id(EOS_TOKEN)
    for name, st in tr.items():
        mm = st.mm(0)
        sample = np.asarray(mm[: min(len(mm), 5_000_000)])
        assert int(sample.max()) < tok.get_vocab_size(), f"token id out of vocab in {name}"
        log(f"  {name:<16} available={st.usable_tokens/1e6:.1f}M max_id={int(sample.max())} eos_share={(sample == eos_id).mean()*100:.3f}%")
    import pyarrow.parquet as pq
    seen = {}
    for s in cfg.sources:
        d = cfg.clean_dir / s.name
        if not d.exists():
            continue
        for shard in sorted(d.glob("shard-*.parquet")):
            t = pq.read_table(shard, columns=["hash", "split"]).to_pydict()
            for h, sp in zip(t["hash"], t["split"]):
                seen.setdefault(h, set()).add(sp)
    leaks = sum(1 for v in seen.values() if len(v) > 1)
    log(f"  documents={len(seen):,} | split leaks={leaks}")
    assert leaks == 0, "document split leakage detected"

    # ---------------- 6. data card + manifest ----------------
    if not stage_done(state, "manifest"):
        log("[6/10] writing data card and SHA-256 manifest ...")
        manifest = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "tokenizer_sha256": sha256_file(cfg.art_dir / "tokenizer.json"), "shards": {}}
        for p in sorted(cfg.tokens_dir.rglob("part-*.bin")):
            manifest["shards"][str(p.relative_to(cfg.tokens_dir))] = {
                "bytes": p.stat().st_size, "sha256": sha256_file(p)}
        atomic_json(cfg.report_dir / "manifest.json", manifest)
        src_rows = "\n".join(
            f"| {s.name} | `{s.repo or s.path}` | `{s.config or ''}` | "
            f"{round(100*s.weight/sum(x.weight for x in cfg.active_sources()),1)}% | {s.license_note} |"
            for s in cfg.sources if (cfg.raw_dir / s.name).exists())
        card = f'''# Arabic pretraining corpus — data card
- UTC build time: {manifest["created_utc"]}
- preset: `{cfg.preset}` | tokenizer: {tok.get_vocab_size():,} | tokenizer SHA-256: `{manifest["tokenizer_sha256"][:16]}…`

## Sources
| name | repository | config | collection share | license |
|---|---|---|---|---|
{src_rows}

## Processing
- Cleaning: NFKC, invisible chars/tags/URLs removed, PII masked, boilerplate lines removed, paragraphs preserved.
- Filters: {json.dumps({k: v for k, v in cfg.quality.__dict__.items() if k != "domain_blocklist"}, ensure_ascii=False)}
- Dedup: exact in-source + MinHash-LSH ({cfg.dedup.bands}×{cfg.dedup.num_perm // cfg.dedup.bands}, shingle={cfg.dedup.shingle}) across sources.
- Split: deterministic from text hash (val={cfg.val_fraction:.4%}, test={cfg.val_fraction:.4%}).

## Token statistics
{ts.to_markdown(index=False)}

## Known limitations
- Rule-based filters may reject poetry/tables/some dialects and may keep some noise.
- Web data contains biases, offensive content, and residual personal data.
- Check each source license and Common Crawl terms before commercial use or redistribution.
'''
        (cfg.report_dir / "DATA_CARD.md").write_text(card, encoding="utf-8")
        log(f"manifest shards={len(manifest['shards'])} | data card written")
        mark(state, state_path, "manifest", manifest_shards=len(manifest["shards"]))
    else:
        log("[6/10] manifest already done")

    # ---------------- 6b. backup prepared data to Drive ----------------
    live_dir = Path("/content/drive/MyDrive/Arabic_GPT_Runs") / f"{cfg.run_name}_live"
    if args.backup_data and not stage_done(state, "data_backup") and live_dir.parent.exists():
        log("[6b] zipping prepared data and copying to Google Drive ...")
        t0 = time.time()
        arch = cfg.path("prepared_data.zip")
        with zipfile.ZipFile(arch, "w", zipfile.ZIP_STORED) as z:
            for p in sorted((cfg.tokens_dir).rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(cfg.root))
            for p in [cfg.art_dir / "tokenizer.json", cfg.art_dir / "tokenizer_meta.json",
                      cfg.report_dir / "manifest.json", cfg.report_dir / "DATA_CARD.md",
                      cfg.report_dir / "token_stats.csv", cfg.report_dir / "near_dedup_report.json",
                      cfg.report_dir / "raw_summary.csv", cfg.path("config.json"), state_path]:
                if p.exists():
                    z.write(p, p.relative_to(cfg.root))
        live_dir.mkdir(parents=True, exist_ok=True)
        tmp = live_dir / "prepared_data.zip.tmp"
        shutil.copy2(arch, tmp)
        os.replace(tmp, live_dir / "prepared_data.zip")
        log(f"[6b] prepared data backup done in {(time.time()-t0)/60:.1f} min | "
            f"{arch.stat().st_size/1024**3:.2f} GiB -> {live_dir/'prepared_data.zip'}")
        mark(state, state_path, "data_backup", prepared_zip_bytes=arch.stat().st_size)
    elif args.backup_data:
        log("[6b] prepared data backup skipped (already done or Drive unavailable)")

    # ---------------- 7. model size + dry run ----------------
    mc = cfg.model
    mc.vocab_size = int(256 * math.ceil(tok.get_vocab_size() / 256))
    raw = ArabicGPT(mc)
    n_params = raw.num_params()
    log(f"[7/10] model params={n_params:,} ({n_params/1e6:.2f}M) | "
        f"weights+optimizer ~{n_params*16/1024**3:.2f} GiB | ckpt ~{n_params*12/1024**3:.2f} GiB")
    del raw

    tsr = TokenSampler(cfg.tokens_dir, "train", mc.block_size, {s.name: s.weight for s in cfg.active_sources()})
    available_train = sum(st.usable_tokens for st in tsr.sources.values())
    log(f"[7b] available train tokens: {available_train/1e6:.1f}M")
    if state.get("target_train_tokens"):
        tps = float(state.get("tok_per_s", 0.0))
        cfg.train.train_tokens = int(state["target_train_tokens"])
        cfg.train.max_wall_hours = float(args.max_wall_hours)
        cfg.save()
        log(f"[7c] reusing measured throughput {tps:,.0f} tok/s and target "
            f"{cfg.train.train_tokens/1e6:.1f}M tokens")
    else:
        log("[7c] dry-run 20 steps ...")
        dry = ProjectConfig.from_dict(cfg.to_dict())
        dry.run_name = "dryrun"
        dry.train.resume = False
        dry.train.log_interval_steps = 5
        dry.train.eval_tokens_per_source = 50_000
        t0 = time.time()
        train(dry, max_steps=20, weights={s.name: s.weight for s in cfg.active_sources()})
        recs = [json.loads(l) for l in open(dry.metrics_path, encoding="utf-8") if '"tok_per_s"' in l]
        tps = float(np.median([x["tok_per_s"] for x in recs[1:]] or [x["tok_per_s"] for x in recs]))
        log(f"dry-run finished in {(time.time()-t0)/60:.1f} min | median {tps:,.0f} tok/s")
        shutil.rmtree(dry.ckpt_dir, ignore_errors=True)

        # Adaptive training budget: max tokens that fit in --train-hours, at most 2 epochs
        # over the available corpus, and never more than the preset budget.
        budget_tokens = int(tps * 3600 * args.train_hours)
        target_tokens = min(int(cfg.train.train_tokens), int(available_train * 2.0), budget_tokens)
        target_tokens = max(50_000_000, target_tokens)
        target_tokens = (target_tokens // cfg.train.global_batch_tokens) * cfg.train.global_batch_tokens
        cfg.train.train_tokens = int(target_tokens)
        cfg.train.max_wall_hours = float(args.max_wall_hours)
        cfg.save()
        log(f"[7d] training target = {cfg.train.train_tokens/1e6:.1f}M tokens "
            f"(budget {budget_tokens/1e6:.1f}M for {args.train_hours}h at {tps:,.0f} tok/s; "
            f"available {available_train/1e6:.1f}M, max 2 epochs)")
        log(f"     expected training time ~{cfg.train.train_tokens/tps/3600:.2f} h")
        mark(state, state_path, "dryrun", tok_per_s=tps, target_train_tokens=cfg.train.train_tokens)

    # ---------------- 8. training ----------------
    if not stage_done(state, "train"):
        log("[8/10] training ...")
        t0 = time.time()
        weights = {s.name: (s.train_weight if s.train_weight is not None else s.weight) for s in cfg.active_sources()}
        result = train(cfg, weights=weights)
        log(f"train() returned: {json.dumps(result, ensure_ascii=True)}")
        if not result.get("done"):
            log("WARNING: training stopped before completion (wall-time limit). Resume the pipeline to continue.")
            state["train_partial"] = True
            state["train_result"] = {k: v for k, v in result.items() if isinstance(v, (int, float, bool))}
            atomic_json(state_path, state)
            return 3
        mark(state, state_path, "train", result=result, train_minutes=round((time.time()-t0)/60, 1))
        log(f"training completed in {(time.time()-t0)/60:.1f} min")
    else:
        log("[8/10] training already done")

    # ---------------- 9. final evaluation + generation ----------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    best = cfg.ckpt_dir / "best.pt"
    load_path = best if best.exists() else cfg.final_model_path
    log(f"[9/10] loading {load_path.name} for final test evaluation ...")
    model, mcfg = load_trained(load_path, device)
    if mcfg.train.dtype == "fp16" or (mcfg.train.dtype == "auto" and torch.cuda.is_available()
                                      and torch.cuda.get_device_capability(0)[0] < 8):
        eval_dtype = torch.float16
    elif torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        eval_dtype = torch.bfloat16
    else:
        eval_dtype = torch.float16
    amp = (torch.autocast("cuda", dtype=eval_dtype) if device == "cuda" else contextlib.nullcontext())
    weights = {s.name: s.weight for s in cfg.active_sources()}
    ev = evaluate_all(model, cfg.tokens_dir, "test", mcfg.model.block_size, 5_000_000, device, amp, weights)
    tab = pd.DataFrame(ev["per_source"]).T[["loss", "ppl", "bpb", "tokens"]]
    tab.loc["MIXTURE"] = [ev["loss"], ev["ppl"], ev["bpb"], tab.tokens.sum()]
    log("\n" + tab.round(4).to_string())
    atomic_json(cfg.report_dir / "test_eval.json", {"per_source": ev["per_source"], "mixture": {
        "loss": ev["loss"], "ppl": ev["ppl"], "bpb": ev["bpb"]}})

    log("[9b] generation samples ...")
    prompts = [
        "تُعد معالجة اللغة العربية من المجالات المهمة في الذكاء الاصطناعي،",
        "تتكون دورة حياة مشروع تعلم الآلة من عدة مراحل،",
        "كانت المدينة في القديم مركزًا تجاريًا مهمًا،",
        "تؤثر التقنيات الحديثة في التعليم من خلال",
    ]
    gen_rows, gen_texts = [], {}
    for temp in (0.6, 0.8, 1.0):
        outs = generate_samples(model, tok, prompts, device, tok.token_to_id(EOS_TOKEN),
                                max_new_tokens=120, temperature=temp, top_k=50, top_p=0.95,
                                repetition_penalty=1.1)
        gen_rows.append({"temperature": temp, **generation_quality(outs)})
        gen_texts[str(temp)] = [{"prompt": p, "output": o} for p, o in zip(prompts, outs)]
        log("  temp=%.1f  %s" % (temp, json.dumps(gen_rows[-1], ensure_ascii=True)))
    atomic_json(cfg.report_dir / "generation.json", {"quality": gen_rows, "samples": gen_texts})
    log("\n" + pd.DataFrame(gen_rows).to_string(index=False))

    # ---------------- 10. export + drive ----------------
    log("[10/10] exporting safetensors ...")
    from safetensors.torch import load_file, save_file
    EXPORT = cfg.path("export")
    EXPORT.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()
          if k != "lm_head.weight"}
    save_file(sd, str(EXPORT / "model.safetensors"), metadata={"format": "pt", "arch": "arabic_gpt"})
    (EXPORT / "config.json").write_text(json.dumps(mcfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    for p in [cfg.art_dir / "tokenizer.json", cfg.art_dir / "tokenizer_meta.json",
              cfg.report_dir / "DATA_CARD.md", cfg.report_dir / "manifest.json",
              cfg.metrics_path, cfg.report_dir / "near_dedup_report.json",
              cfg.report_dir / "test_eval.json", cfg.report_dir / "generation.json"]:
        if p.exists():
            shutil.copy2(p, EXPORT / p.name)
    (EXPORT / "README.md").write_text(f'''# Arabic GPT ({n_params/1e6:.0f}M) — base language model

- preset: {cfg.preset} | context {mcfg.model.block_size} | vocab {mcfg.model.vocab_size}
- training tokens: {cfg.train.train_tokens:,}
- final test loss/ppl/BPB: see `test_eval.json`
- load with `safetensors.torch.load_file`, then `model.load_state_dict(sd, strict=False)`
  and re-tie `lm_head.weight = tok_emb.weight`.
- start generation with `<|endoftext|>` then the prompt.
- limitations: base LM, does not follow instructions, may hallucinate and reflect web biases.
  See `DATA_CARD.md`.
''', encoding="utf-8")

    # reload test
    m2 = ArabicGPT(mcfg.model)
    m2.load_state_dict(load_file(str(EXPORT / "model.safetensors")), strict=False)
    m2.lm_head.weight = m2.tok_emb.weight
    x = torch.randint(0, mcfg.model.vocab_size, (1, 32))
    with torch.no_grad():
        d = (m2.eval()(x)[0] - model.cpu().eval()(x)[0]).abs().max().item()
    log(f"export reload max diff: {d:.3e}")
    arch = shutil.make_archive(str(cfg.path("arabic_gpt_export")), "zip", EXPORT)
    log(f"export archive: {arch} ({os.path.getsize(arch)/1024**2:.1f} MiB)")
    mark(state, state_path, "export", archive=arch, export_dir=str(EXPORT))

    drive = Path("/content/drive/MyDrive")
    if drive.exists():
        log("copying models to Google Drive ...")
        stamp = time.strftime("%Y%m%d_%H%M")
        dst = drive / "Arabic_GPT_Runs" / f"{cfg.run_name}_{stamp}"
        dst.mkdir(parents=True, exist_ok=True)
        for p in [Path(arch), cfg.final_model_path, cfg.ckpt_dir / "best.pt",
                  cfg.ckpt_dir / "latest.json", cfg.report_dir / "test_eval.json",
                  cfg.report_dir / "generation.json", cfg.report_dir / "DATA_CARD.md",
                  cfg.report_dir / "manifest.json", cfg.metrics_path, cfg.path("config.json")]:
            if p.exists():
                log(f"  drive <- {p.name} ({p.stat().st_size/1024**2:.1f} MiB)")
                shutil.copy2(p, dst / p.name)
        summary = {
            "run_name": cfg.run_name, "preset": cfg.preset, "scale": args.scale,
            "params": n_params, "train_tokens": cfg.train.train_tokens,
            "test_eval": json.loads((cfg.report_dir / "test_eval.json").read_text()),
            "generation_quality": gen_rows,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        atomic_json(dst / "RUN_SUMMARY.json", summary)
        (dst / "RUN_SUMMARY.md").write_text(
            f"# Arabic GPT run\n\n```json\n{json.dumps(summary, ensure_ascii=False, indent=2)}\n```\n",
            encoding="utf-8")
        log(f"drive upload complete: {dst}")
        mark(state, state_path, "drive", drive_dir=str(dst))
    else:
        log("WARNING: Google Drive is not mounted; models stay in /content and are ready to copy.")
        (cfg.report_dir / "DRIVE_UPLOAD_PENDING.txt").write_text(
            "Google Drive was not mounted. Upload /content/arabic_gpt_work/arabic_gpt_export.zip "
            "and checkpoints/main/best.pt to Drive.\n", encoding="utf-8")

    mark(state, state_path, "pipeline")
    log("PIPELINE_DONE")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="t4")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--workdir", default="/content/arabic_gpt_work")
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--tokenizer-chars", type=int, default=150_000_000)
    ap.add_argument("--train-hours", type=float, default=6.0)
    ap.add_argument("--max-wall-hours", type=float, default=10.5)
    ap.add_argument("--micro-batch", type=int, default=0)
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    ap.add_argument("--backup-data", action="store_true")
    args = ap.parse_args()
    try:
        return run(args)
    except Exception:
        log("PIPELINE_FAILED")
        traceback.print_exc()
        try:
            cfg = make_config(args.preset, args.workdir)
            (Path(args.workdir) / "logs").mkdir(parents=True, exist_ok=True)
            (Path(args.workdir) / "logs" / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
