"""arabic_gpt.evaluate — خسارة/Perplexity/Bits-per-byte لكل مصدر + مقاييس جودة التوليد."""
from __future__ import annotations

import math
import re

import numpy as np
import torch
import torch.distributed as dist

from .arabic_text import ARABIC_LETTER_RE
from .data import SourceTokens, discover, eval_windows, load_window


@torch.no_grad()
def eval_source(model, src: SourceTokens, block_size: int, max_tokens: int, device: str, autocast_ctx,
                micro_bs: int = 4, rank: int = 0, world: int = 1) -> dict:
    """يقيس على نوافذ ثابتة. BPB مستقل عن المُرمِّز: bits = loss·tokens / ln2 ، مقسومًا على بايتات النص."""
    wins = eval_windows(src, block_size, max_tokens)[rank::world]
    loss_sum, n_tok = 0.0, 0
    for i in range(0, len(wins), micro_bs):
        xs, ys = zip(*[load_window(src, fi, off, block_size) for fi, off in wins[i:i + micro_bs]])
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        with autocast_ctx:
            _, loss = model(x, y)
        loss_sum += float(loss) * y.numel()
        n_tok += y.numel()
    t = torch.tensor([loss_sum, n_tok], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(t)
    loss_sum, n_tok = float(t[0]), int(t[1])
    if n_tok == 0:
        return {"loss": float("nan"), "ppl": float("nan"), "bpb": float("nan"), "tokens": 0}
    loss = loss_sum / n_tok
    bpb = loss * n_tok / math.log(2) / (n_tok * src.bytes_per_token)
    return {"loss": loss, "ppl": math.exp(min(loss, 20)), "bpb": bpb, "tokens": n_tok}


def evaluate_all(model, tokens_dir, split: str, block_size: int, max_tokens_per_source: int, device: str,
                 autocast_ctx, weights: dict | None = None, rank: int = 0, world: int = 1) -> dict:
    was_training = model.training
    model.eval()
    srcs = discover(tokens_dir, split, block_size)
    per = {n: eval_source(model, s, block_size, max_tokens_per_source, device, autocast_ctx, rank=rank, world=world)
           for n, s in srcs.items()}
    names = [n for n in per if per[n]["tokens"] > 0]
    w = np.array([(weights or {}).get(n, 1.0) for n in names], dtype=np.float64)
    w = w / w.sum() if w.sum() > 0 else np.ones(len(names)) / max(1, len(names))
    mix_loss = float(sum(wi * per[n]["loss"] for wi, n in zip(w, names))) if names else float("nan")
    mix_bpb = float(sum(wi * per[n]["bpb"] for wi, n in zip(w, names))) if names else float("nan")
    if was_training:
        model.train()
    return {"per_source": per, "loss": mix_loss, "ppl": math.exp(min(mix_loss, 20)) if names else float("nan"), "bpb": mix_bpb}


# ----------------------------------------------------------------------------
# جودة التوليد
# ----------------------------------------------------------------------------
def distinct_n(text: str, n: int) -> float:
    w = text.split()
    grams = list(zip(*[w[i:] for i in range(n)]))
    return len(set(grams)) / max(1, len(grams))


def generation_quality(texts: list[str]) -> dict:
    """distinct-n (التنوع)، نسبة تكرار 4-grams، ونسبة الحروف العربية."""
    out = {"distinct_1": [], "distinct_2": [], "repeat_4gram": [], "arabic_ratio": []}
    for t in texts:
        out["distinct_1"].append(distinct_n(t, 1))
        out["distinct_2"].append(distinct_n(t, 2))
        out["repeat_4gram"].append(1 - distinct_n(t, 4))
        alpha = len(re.findall(r"[^\W\d_]", t))
        out["arabic_ratio"].append(len(ARABIC_LETTER_RE.findall(t)) / max(1, alpha))
    return {k: round(float(np.mean(v)), 3) if v else float("nan") for k, v in out.items()}


def generate_samples(model, tok, prompts: list[str], device: str, eos_id: int, n_per_prompt: int = 1, **gen_kw):
    """يبدأ بـ EOS كما في التدريب (كل وثيقة مسبوقة بـ EOS) ثم النص الموجِّه، ويعيد التتمة المولَّدة فقط."""
    outs = []
    for p in prompts:
        ids = [eos_id] + tok.encode(p).ids
        for _ in range(n_per_prompt):
            x = torch.tensor([ids], dtype=torch.long, device=device)
            y = model.generate(x, eos_id=eos_id, **gen_kw)[0].tolist()[len(ids):]   # التتمة فقط
            outs.append(tok.decode(y))
    return outs


def load_trained(path, device: str = "cpu"):
    """يحمّل نموذجًا مدرَّبًا (model_final_*.pt أو best.pt أو ckpt-*.pt) مع إعداداته."""
    from .config import ProjectConfig
    from .model import ArabicGPT
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ProjectConfig.from_dict(ck["cfg"])
    m = ArabicGPT(cfg.model).to(device)
    m.load_state_dict(ck["model"])
    return m.eval(), cfg