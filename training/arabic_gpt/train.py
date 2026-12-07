"""arabic_gpt.train — حلقة تدريب إنتاجية: DDP، AMP، تراكم تدرجات، جدولة LR، Checkpoints ذرّية، استئناف."""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .config import ProjectConfig
from .data import Prefetcher, TokenSampler
from .evaluate import evaluate_all
from .model import ArabicGPT
from .tokenization import padded_vocab


def lr_at(step: int, tc, total_steps: int) -> float:
    lo = tc.lr * tc.min_lr_ratio
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / max(1, tc.warmup_steps)
    if tc.schedule == "wsd":                       # Warmup-Stable-Decay: يسمح بمواصلة التدريب دون إعادة الجدولة
        start = int(total_steps * (1 - tc.wsd_decay_frac))
        if step < start:
            return tc.lr
        return tc.lr + (lo - tc.lr) * (step - start) / max(1, total_steps - start)
    if step >= total_steps:
        return lo
    r = (step - tc.warmup_steps) / max(1, total_steps - tc.warmup_steps)
    return lo + 0.5 * (tc.lr - lo) * (1 + math.cos(math.pi * r))


def _atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _latest(ckpt_dir: Path):
    f = ckpt_dir / "latest.json"
    if f.exists():
        p = ckpt_dir / json.loads(f.read_text())["file"]
        if p.exists():
            return p
    return None


def train(cfg: ProjectConfig, max_steps: int | None = None, weights: dict | None = None) -> dict:
    tc, mc = cfg.train, cfg.model
    # ---------- التوزيع ----------
    rank, world, local = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))
    cuda = torch.cuda.is_available()
    ddp = world > 1
    if ddp:
        torch.cuda.set_device(local) if cuda else None
        dist.init_process_group("nccl" if cuda else "gloo")
    device = f"cuda:{local}" if cuda else "cpu"
    master = rank == 0
    torch.manual_seed(tc.seed + rank); random.seed(tc.seed + rank); np.random.seed(tc.seed + rank)
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    # ---------- دقة الحساب ----------
    if tc.dtype == "auto":
        dt = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
    else:
        dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[tc.dtype]
    use_amp = dt != torch.float32
    ctx = torch.autocast(device_type="cuda" if cuda else "cpu", dtype=dt) if use_amp else contextlib.nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=(cuda and dt == torch.float16))

    # ---------- حجم الدفعة ----------
    per_micro = tc.micro_batch_size * mc.block_size * world
    assert tc.global_batch_tokens % per_micro == 0, \
        f"global_batch_tokens ({tc.global_batch_tokens}) يجب أن يقبل القسمة على micro_bs×block×world = {per_micro}"
    accum = tc.global_batch_tokens // per_micro
    total_steps = max(1, tc.train_tokens // tc.global_batch_tokens)
    if max_steps:
        total_steps = min(total_steps, max_steps)

    # ---------- النموذج ----------
    mc.vocab_size = padded_vocab(mc.vocab_size, cfg.tok.pad_to_multiple)
    raw = ArabicGPT(mc).to(device)
    n_params = raw.num_params()
    fpt = raw.flops_per_token()
    model = torch.compile(raw) if tc.compile else raw
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local] if cuda else None)

    decay = [p for n, p in raw.named_parameters() if p.dim() >= 2 and "tok_emb" not in n]
    no_decay = [p for n, p in raw.named_parameters() if not (p.dim() >= 2 and "tok_emb" not in n)]
    kw = dict(lr=tc.lr, betas=tuple(tc.betas), eps=1e-8)
    if cuda:
        kw["fused"] = True
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], **kw)

    # ---------- البيانات ----------
    weights = weights or {s.name: (s.train_weight if s.train_weight is not None else s.weight) for s in cfg.sources}
    sampler = TokenSampler(cfg.tokens_dir, "train", mc.block_size, weights, seed=tc.seed, rank=rank)
    pre = Prefetcher(sampler, tc.micro_batch_size, device, tc.prefetch)

    # ---------- الاستئناف ----------
    cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    step, tokens_seen, best_val = 0, 0, float("inf")
    if tc.resume and (p := _latest(cfg.ckpt_dir)):
        ck = torch.load(p, map_location=device, weights_only=False)
        raw.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        if ck.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler"])
        step, tokens_seen, best_val = ck["step"], ck["tokens_seen"], ck["best_val"]
        try:
            sampler.load_state(ck["sampler"])
        except Exception:
            pass
        if master:
            print(f"استئناف من {p.name}: الخطوة {step:,} | الرموز {tokens_seen:,}")

    def save(tag: str):
        if not master:
            return
        obj = {"step": step, "tokens_seen": tokens_seen, "best_val": best_val, "model": raw.state_dict(),
               "optimizer": opt.state_dict(), "scaler": scaler.state_dict() if scaler.is_enabled() else None,
               "sampler": sampler.state(), "cfg": cfg.to_dict()}
        name = f"ckpt-{step:08d}.pt" if tag == "step" else f"{tag}.pt"
        _atomic_save(obj, cfg.ckpt_dir / name)
        if tag == "step":
            (cfg.ckpt_dir / "latest.json").write_text(json.dumps({"file": name, "step": step}))
            olds = sorted(cfg.ckpt_dir.glob("ckpt-*.pt"))[:-tc.keep_last_ckpts]
            for o in olds:
                o.unlink(missing_ok=True)

    # ---------- تسجيل ----------
    log_f = open(cfg.metrics_path, "a", encoding="utf-8") if master else None
    wb = None
    if tc.use_wandb and master:
        import wandb
        wb = wandb.init(project=tc.wandb_project, config=cfg.to_dict(), resume="allow")

    def log(rec: dict):
        if master:
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            if wb:
                wb.log(rec, step=rec.get("step"))

    stop = {"flag": False}
    try:
        signal.signal(signal.SIGTERM, lambda *a: stop.update(flag=True))
    except ValueError:
        pass

    if master:
        print(f"المعاملات: {n_params / 1e6:.1f}M | dtype={dt} | accum={accum} | الخطوات={total_steps:,} | "
              f"رموز/خطوة={tc.global_batch_tokens:,} | world={world}")
        for r in sampler.epochs_table(total_steps * tc.global_batch_tokens):
            flag = "  ⚠ تكرار مرتفع" if r["epochs"] > 4 else ""
            print(f"  {r['source']:<16} حصة {r['share_%']:>5}% | متاح {r['available_M']:>8}M | مطلوب {r['needed_M']:>8}M | epochs {r['epochs']}{flag}")

    # ---------- الحلقة ----------
    t_start = time.time()
    t_log, tok_log = time.time(), 0
    skipped = 0
    model.train()
    opt.zero_grad(set_to_none=True)
    while step < total_steps:
        lr = lr_at(step, tc, total_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = torch.zeros((), device=device)
        for micro in range(accum):
            x, y = pre.next()
            if ddp:
                model.require_backward_grad_sync = micro == accum - 1
            with ctx:
                _, loss = model(x, y)
            loss = loss / accum
            (scaler.scale(loss) if scaler.is_enabled() else loss).backward()
            loss_acc += loss.detach()
        if scaler.is_enabled():
            scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(raw.parameters(), tc.grad_clip)
        if scaler.is_enabled():
            scaler.step(opt); scaler.update()
        elif torch.isfinite(gn):
            opt.step()
        else:
            skipped += 1
        opt.zero_grad(set_to_none=True)
        step += 1
        tokens_seen += tc.global_batch_tokens
        tok_log += tc.global_batch_tokens

        if step % tc.log_interval_steps == 0 or step == 1:
            l = loss_acc.clone()
            if ddp:
                dist.all_reduce(l); l /= world
            if cuda:
                torch.cuda.synchronize()
            now = time.time()
            tps = tok_log / max(1e-9, now - t_log)
            mfu = (tps * fpt / (tc.gpu_peak_tflops * 1e12 * world)) if tc.gpu_peak_tflops else None
            eta = (total_steps - step) * tc.global_batch_tokens / max(1.0, tps) / 3600
            rec = {"step": step, "loss": float(l), "lr": lr, "grad_norm": float(gn), "tok_per_s": int(tps),
                   "mfu": round(mfu, 3) if mfu else None, "tokens_seen": tokens_seen, "skipped_steps": skipped}
            log(rec)
            if master:
                print(f"step {step:>7}/{total_steps} | loss {float(l):.4f} | lr {lr:.2e} | gn {float(gn):.2f} | "
                      f"{int(tps):,} tok/s" + (f" | MFU {mfu * 100:.1f}%" if mfu else "") + f" | ETA {eta:.2f}h")
            t_log, tok_log = now, 0

        if step % tc.eval_interval_steps == 0 or step == total_steps:
            ev = evaluate_all(raw, cfg.tokens_dir, "val", mc.block_size, tc.eval_tokens_per_source, device, ctx,
                              weights, rank, world)
            rec = {"step": step, "val_loss": ev["loss"], "val_ppl": ev["ppl"], "val_bpb": ev["bpb"],
                   **{f"val_loss/{n}": v["loss"] for n, v in ev["per_source"].items()}}
            log(rec)
            if master:
                per = " | ".join(f"{n} {v['loss']:.3f}" for n, v in ev["per_source"].items())
                print(f"  ── VAL step {step}: loss {ev['loss']:.4f} | ppl {ev['ppl']:.1f} | bpb {ev['bpb']:.3f}  [{per}]")
            if ev["loss"] < best_val:
                best_val = ev["loss"]
                save("best")
        if step % tc.ckpt_interval_steps == 0 or step == total_steps or stop["flag"] or \
                (tc.max_wall_hours and (time.time() - t_start) / 3600 > tc.max_wall_hours):
            save("step")
            if stop["flag"] or (tc.max_wall_hours and (time.time() - t_start) / 3600 > tc.max_wall_hours):
                if master:
                    print("إيقاف مُنسَّق بعد حفظ Checkpoint (SIGTERM أو حد الوقت).")
                break
    pre.close()
    done = step >= total_steps
    if master and done:
        _atomic_save({"model": raw.state_dict(), "cfg": cfg.to_dict(), "step": step, "tokens_seen": tokens_seen,
                      "best_val": best_val}, cfg.final_model_path)
        cfg.save(cfg.art_dir / f"config_{cfg.run_name}.json")
        print(f"اكتمل التدريب: {tokens_seen:,} رمزًا | أفضل خسارة تحقق {best_val:.4f}")
    if log_f:
        log_f.close()
    if ddp:
        dist.barrier()
        dist.destroy_process_group()
    return {"step": step, "tokens_seen": tokens_seen, "best_val": best_val, "done": done, "n_params": n_params}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, help="مسار config.json")
    ap.add_argument("--max_steps", type=int, default=None)
    a = ap.parse_args()
    train(ProjectConfig.load(a.cfg), max_steps=a.max_steps)


if __name__ == "__main__":
    main()