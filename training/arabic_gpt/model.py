"""arabic_gpt.model — Decoder Transformer حديث: RMSNorm + RoPE + GQA + SwiGLU + QK-Norm + KV-cache."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dt)


def build_rope_cache(seq_len: int, head_dim: int, theta: float):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv)   # (T, hd/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    """x: (B,H,T,hd) — نصف الأبعاد الأول يُدوَّر مع النصف الثاني (صيغة rotate-half)."""
    dt = x.dtype
    x = x.float()
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    cos, sin = cos[None, None], sin[None, None]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(dt)


class Attention(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        assert c.n_embd % c.n_head == 0 and c.n_head % c.n_kv_head == 0
        assert c.head_dim % 2 == 0, "RoPE تتطلب head_dim زوجيًا"
        self.nh, self.nkv, self.hd = c.n_head, c.n_kv_head, c.head_dim
        self.wqkv = nn.Linear(c.n_embd, (c.n_head + 2 * c.n_kv_head) * c.head_dim, bias=False)
        self.wo = nn.Linear(c.n_head * c.head_dim, c.n_embd, bias=False)
        self.q_norm = RMSNorm(c.head_dim, c.norm_eps) if c.qk_norm else None
        self.k_norm = RMSNorm(c.head_dim, c.norm_eps) if c.qk_norm else None
        self.dropout = c.dropout

    def forward(self, x, cos, sin, cache: dict | None = None):
        B, T, _ = x.shape
        q, k, v = self.wqkv(x).split([self.nh * self.hd, self.nkv * self.hd, self.nkv * self.hd], dim=-1)
        q = q.view(B, T, self.nh, self.hd).transpose(1, 2)
        k = k.view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = v.view(B, T, self.nkv, self.hd).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        if self.nkv != self.nh:                       # GQA: نكرر رؤوس K/V لتطابق رؤوس Q
            r = self.nh // self.nkv
            k, v = k.repeat_interleave(r, dim=1), v.repeat_interleave(r, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0,
                                           is_causal=(q.size(2) == k.size(2)))
        return self.wo(y.transpose(1, 2).reshape(B, T, self.nh * self.hd))


class SwiGLU(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.w13 = nn.Linear(c.n_embd, 2 * c.mlp_hidden, bias=False)
        self.w2 = nn.Linear(c.mlp_hidden, c.n_embd, bias=False)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        a, b = self.w13(x).chunk(2, dim=-1)
        return self.drop(self.w2(F.silu(a) * b))


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.n1, self.attn = RMSNorm(c.n_embd, c.norm_eps), Attention(c)
        self.n2, self.mlp = RMSNorm(c.n_embd, c.norm_eps), SwiGLU(c)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.n1(x), cos, sin, cache)
        return x + self.mlp(self.n2(x))


class ArabicGPT(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.cfg = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.n_embd)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.norm = RMSNorm(c.n_embd, c.norm_eps)
        self.lm_head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        if c.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        cos, sin = build_rope_cache(c.block_size, c.head_dim, c.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for n, p in self.named_parameters():          # تهيئة مقلَّصة للإسقاطات المضافة إلى التيار المتبقي
            if n.endswith("wo.weight") or n.endswith("w2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def flops_per_token(self) -> float:
        c = self.cfg
        return 6 * self.num_params() + 12 * c.n_layer * c.n_embd * c.block_size

    def forward(self, idx, targets=None, caches=None, start_pos: int = 0, last_only: bool = False):
        B, T = idx.shape
        if start_pos + T > self.cfg.block_size:
            raise ValueError("التسلسل أطول من block_size")
        x = self.tok_emb(idx)
        cos, sin = self.cos[start_pos:start_pos + T], self.sin[start_pos:start_pos + T]
        for i, blk in enumerate(self.blocks):
            if self.cfg.grad_checkpointing and self.training and caches is None:
                x = checkpoint(blk, x, cos, sin, None, use_reentrant=False)
            else:
                x = blk(x, cos, sin, None if caches is None else caches[i])
        x = self.norm(x)
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
            return logits, loss
        return self.lm_head(x[:, -1:, :] if last_only else x), None

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=128, temperature=0.8, top_k=50, top_p=0.95,
                 repetition_penalty=1.1, eos_id=None):
        self.eval()
        B = idx.size(0)
        caches = [dict() for _ in self.blocks]
        idx = idx[:, -(self.cfg.block_size - 1):]
        logits, _ = self(idx, caches=caches, start_pos=0, last_only=True)
        out, pos = idx, idx.size(1)
        done = torch.zeros(B, dtype=torch.bool, device=idx.device)
        for _ in range(max_new_tokens):
            if pos >= self.cfg.block_size:
                break
            lg = logits[:, -1, :].float()
            if repetition_penalty != 1.0:
                sc = lg.gather(1, out)
                lg.scatter_(1, out, torch.where(sc < 0, sc * repetition_penalty, sc / repetition_penalty))
            if temperature <= 0:
                nxt = lg.argmax(-1, keepdim=True)
            else:
                lg = lg / temperature
                if top_k:
                    kth = torch.topk(lg, min(top_k, lg.size(-1)))[0][:, -1:]
                    lg = lg.masked_fill(lg < kth, float("-inf"))
                if top_p and top_p < 1.0:
                    sl, si = torch.sort(lg, descending=True)
                    cp = torch.cumsum(F.softmax(sl, -1), -1)
                    rm = cp - F.softmax(sl, -1) > top_p
                    sl = sl.masked_fill(rm, float("-inf"))
                    lg = torch.full_like(lg, float("-inf")).scatter(1, si, sl)
                nxt = torch.multinomial(F.softmax(lg, -1), 1)
            if eos_id is not None:
                nxt = torch.where(done[:, None], torch.full_like(nxt, eos_id), nxt)
                done |= nxt.squeeze(1) == eos_id
            out = torch.cat([out, nxt], dim=1)
            if eos_id is not None and bool(done.all()):
                break
            logits, _ = self(nxt, caches=caches, start_pos=pos, last_only=True)
            pos += 1
        return out