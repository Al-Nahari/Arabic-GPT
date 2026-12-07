"""Inference engine: checkpoint loading, tokenizer discovery/validation,
prompt building and streaming sampling for the Arabic GPT base model.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
import traceback
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from model import ArabicGPT, ModelConfig

APP_DIR = Path(__file__).resolve().parent
REPO_DIR = APP_DIR.parent
MODELS_DIR = REPO_DIR / "models"
MODEL_FILENAME = "model_final_main.pt"
TOKENIZER_FILENAME = "tokenizer.json"
ENV_MODEL = "ARABIC_GPT_MODEL"
ENV_TOKENIZER = "ARABIC_GPT_TOKENIZER"

EOS_TOKEN = "<|endoftext|>"
REQUIRED_SPECIALS = [
    "<|endoftext|>", "<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>",
]
EXPECTED_TOKENIZER_SHA256 = (
    "b6bba6319000c96c9c4d177ecc724473fadae481955873dd2f8095d8645eb9bb"
)
SPECIAL_RE = re.compile(r"<\|[^|>\n]{1,40}\|>")
TRAILING_SPECIAL_RE = re.compile(r"<\|[^|>\n]{1,40}\|>\s*$")

MODES = ("chat", "complete", "qa")

DEFAULT_PARAMS = {
    "temperature": 0.85,
    "top_p": 0.95,
    "top_k": 50,
    "repetition_penalty": 1.12,
    "max_new_tokens": 260,
    "no_repeat_ngram": 0,
    "seed": None,
}


class TokenizerRejected(Exception):
    def __init__(self, message: str, expected: str = "", actual: str = ""):
        super().__init__(message)
        self.message = message
        self.expected = expected
        self.actual = actual


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_tokenizer_bytes(data: bytes) -> dict:
    """Validate a tokenizer.json payload without keeping it in memory."""
    info = {
        "valid": False,
        "vocab": None,
        "sha256": sha256_bytes(data),
        "verified": False,
        "reason": "",
        "missing_specials": [],
    }
    try:
        tok = Tokenizer.from_str(data.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        info["reason"] = f"تعذّر قراءة الملف كمُرمِّز HuggingFace: {exc}"
        return info
    try:
        vocab = tok.get_vocab_size()
    except Exception:  # noqa: BLE001
        vocab = None
    info["vocab"] = vocab
    missing = [t for t in REQUIRED_SPECIALS if tok.token_to_id(t) is None]
    info["missing_specials"] = missing
    if vocab != 32768:
        info["reason"] = f"حجم المفردات {vocab} لا يطابق النموذج (المطلوب 32768)."
        return info
    if missing:
        info["reason"] = "رموز خاصة ناقصة: " + "، ".join(missing)
        return info
    if info["sha256"] == EXPECTED_TOKENIZER_SHA256:
        info["verified"] = True
        info["reason"] = "تم التحقق من بصمة SHA-256 الخاصة بالنموذج."
    else:
        info["reason"] = (
            "المفردات صحيحة ولكن بصمة الملف لا تطابق مُرمِّز هذا النموذج. "
            "استخدامه قد يُنتج نصًا غير مفهوم."
        )
    info["valid"] = True
    return info


def tokenizer_from_zip(zpath: Path) -> bytes | None:
    try:
        with zipfile.ZipFile(zpath) as zf:
            names = [n for n in zf.namelist() if n.endswith("tokenizer.json")]
            if not names:
                return None
            names.sort(key=len)
            return zf.read(names[0])
    except Exception:  # noqa: BLE001
        return None


def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip().strip('"')
    return Path(raw).expanduser() if raw else None


def default_model_path(app_dir: Path = APP_DIR) -> Path:
    """Resolve the checkpoint from an env var or the repo's models/ folder."""
    env = _env_path(ENV_MODEL)
    if env:
        return env
    app_dir = Path(app_dir).resolve()
    repo = app_dir.parent
    candidates = [
        repo / "models" / MODEL_FILENAME,
        app_dir / MODEL_FILENAME,
        repo / MODEL_FILENAME,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def auto_detect_tokenizer(app_dir: Path = APP_DIR) -> tuple[bytes, str] | None:
    """Look in the repo assets, the app folder and legacy user folders."""
    app_dir = Path(app_dir).resolve()
    repo = app_dir.parent
    home = Path.home()
    desktop = home / "Desktop"
    downloads = home / "Downloads"
    candidates: list[Path] = [
        repo / "models" / TOKENIZER_FILENAME,
        repo / "artifacts" / TOKENIZER_FILENAME,
        app_dir / TOKENIZER_FILENAME,
        app_dir / "artifacts" / TOKENIZER_FILENAME,
        app_dir / "export" / TOKENIZER_FILENAME,
        app_dir / "arabic_gpt_export.zip",
        desktop / TOKENIZER_FILENAME,
        desktop / "arabic_gpt_export.zip",
        downloads / TOKENIZER_FILENAME,
        downloads / "arabic_gpt_export.zip",
        desktop / "nlp" / "arabic_gpt_work" / "artifacts" / TOKENIZER_FILENAME,
        desktop / "nlp" / "arabic_gpt_work" / "export" / TOKENIZER_FILENAME,
    ]
    env = _env_path(ENV_TOKENIZER)
    if env:
        candidates.insert(0, env)
    # Any export zip the user downloaded under a slightly different name.
    for base in (downloads, desktop):
        if base.exists():
            try:
                candidates.extend(sorted(base.glob("*export*.zip")))
                candidates.extend(sorted(base.glob("arabic_gpt_export*.zip")))
            except OSError:
                pass

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            if not cand.is_file():
                continue
            if cand.suffix.lower() == ".zip":
                data = tokenizer_from_zip(cand)
                if data is None:
                    continue
                source = f"{cand.name} ← tokenizer.json"
            else:
                data = cand.read_bytes()
                source = cand.name
            info = inspect_tokenizer_bytes(data)
            if info["valid"] and info["verified"]:
                return data, source
        except OSError:
            continue
    return None


def _clean_text(text: str) -> str:
    return SPECIAL_RE.sub("", text).replace("\r\n", "\n").replace("\r", "\n").strip()


def _fmt_num(n: int | float) -> str:
    return f"{n:,}"


class ChatEngine:
    def __init__(self, app_dir: Path = APP_DIR, model_path: Path | None = None):
        self.app_dir = Path(app_dir).resolve()
        self.repo_dir = self.app_dir.parent
        self.models_dir = self.repo_dir / "models"
        self.model_path = (
            Path(model_path).expanduser()
            if model_path
            else default_model_path(self.app_dir)
        )
        self.tokenizer_path: Path | None = None
        self.model: ArabicGPT | None = None
        self.tokenizer: Tokenizer | None = None
        self.eos_id: int | None = None
        self.model_info: dict = {}
        self.tok_info: dict = {}
        self.state = "starting"
        self.stage = "بدء التشغيل"
        self.error = ""
        self.error_detail = ""
        self.loaded_at: float | None = None
        self.busy = False
        self.generation_lock = threading.Lock()
        self.tok_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.device = "cpu"
        self.threads = max(1, min(8, os.cpu_count() or 4))

    def _tokenizer_target(self) -> Path:
        """Prefer models/tokenizer.json; fall back to the app folder if read-only."""
        env = _env_path(ENV_TOKENIZER)
        target = env if env else self.models_dir / TOKENIZER_FILENAME
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            target = self.app_dir / TOKENIZER_FILENAME
        return target

    # ------------------------------------------------------------------ load
    def load(self, tokenizer_path: str | Path | None = None) -> None:
        t0 = time.time()
        try:
            self.state = "loading"
            self.stage = "قراءة ملف النموذج (137MB)…"
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"لم يُعثر على ملف النموذج: {self.model_path}\n"
                    "ضع model_final_main.pt في مجلد models/، أو مرّر --model بالمسار."
                )

            stage_t = time.time()
            ckpt = torch.load(
                self.model_path, map_location="cpu", weights_only=True, mmap=True
            )
            cfg_dict = dict(ckpt["cfg"]["model"])
            mcfg = ModelConfig.from_dict(cfg_dict)

            self.stage = "بناء الشبكة وتحميل الأوزان…"
            model = ArabicGPT(mcfg)
            model.load_state_dict(ckpt["model"], strict=True)
            model.eval()
            torch.set_grad_enabled(False)
            try:
                torch.set_num_threads(self.threads)
                torch.set_num_interop_threads(max(1, min(4, self.threads)))
            except Exception:  # noqa: BLE001
                pass

            self.model = model
            self.model_info = {
                "params": int(model.num_params()),
                "layers": mcfg.n_layer,
                "embd": mcfg.n_embd,
                "heads": mcfg.n_head,
                "kv_heads": mcfg.n_kv_head,
                "context": mcfg.block_size,
                "vocab": mcfg.vocab_size,
                "tied_embeddings": bool(mcfg.tie_embeddings),
                "step": int(ckpt.get("step") or 0),
                "tokens_seen": int(ckpt.get("tokens_seen") or 0),
                "best_val": float(ckpt.get("best_val") or 0.0),
                "file_mb": round(self.model_path.stat().st_size / (1024 * 1024), 1),
                "load_seconds": round(time.time() - stage_t, 1),
            }

            self.stage = "البحث عن المُرمِّز…"
            chosen = Path(tokenizer_path) if tokenizer_path else None
            if chosen:
                self._install_tokenizer(chosen, force=True, persist=False)
            else:
                found = auto_detect_tokenizer(self.app_dir)
                if found is not None:
                    data, source = found
                    target = self._tokenizer_target()
                    if not target.exists() or sha256_file(target) != sha256_bytes(data):
                        target.write_bytes(data)
                    self._install_tokenizer(target, force=True, persist=False)
                    self.tok_info["source"] = source

            self.state = "ready" if (self.tokenizer is not None) else "needs_tokenizer"
            self.stage = "جاهز" if self.tokenizer is not None else "بانتظار المُرمِّز"
            self.loaded_at = time.time()
            self.model_info["load_seconds"] = round(time.time() - t0, 1)
        except Exception as exc:  # noqa: BLE001
            self.state = "error"
            self.stage = "فشل التحميل"
            self.error = str(exc)
            self.error_detail = traceback.format_exc()
            print("[engine] load failed:", exc, flush=True)
            traceback.print_exc()

    # ------------------------------------------------------------- tokenizer
    def _install_tokenizer(self, path: Path, force: bool = False, persist: bool = True) -> dict:
        path = Path(path)
        data = path.read_bytes()
        info = inspect_tokenizer_bytes(data)
        if not info["valid"]:
            raise TokenizerRejected(info["reason"])
        if not info["verified"] and not force:
            raise TokenizerRejected(info["reason"], EXPECTED_TOKENIZER_SHA256, info["sha256"])

        if persist:
            target = self._tokenizer_target()
            if path.resolve() != target.resolve():
                target.write_bytes(data)
                path = target
                info["sha256"] = sha256_bytes(data)

        tok = Tokenizer.from_file(str(path))
        eos_id = tok.token_to_id(EOS_TOKEN)
        with self.tok_lock:
            self.tokenizer = tok
            self.tokenizer_path = path
            self.eos_id = eos_id
            self.tok_info = {
                **info,
                "path": str(path),
                "name": path.name,
                "eos_id": eos_id,
                "expected_sha256": EXPECTED_TOKENIZER_SHA256,
                "source": self.tok_info.get("source") or path.name,
            }
            if self.model is not None and self.state in ("needs_tokenizer", "ready"):
                self.state = "ready"
                self.stage = "جاهز"
        return self.tok_info

    def load_tokenizer_file(self, path: str | Path, force: bool = False) -> dict:
        if self.model is None:
            raise RuntimeError("النموذج لم يُحمَّل بعد.")
        if self.generation_lock.locked():
            raise RuntimeError("لا يمكن تغيير المُرمِّز أثناء توليد نص.")
        return self._install_tokenizer(Path(path), force=force, persist=True)

    def load_tokenizer_bytes(self, data: bytes, filename: str = TOKENIZER_FILENAME,
                             force: bool = False) -> dict:
        if self.model is None:
            raise RuntimeError("النموذج لم يُحمَّل بعد.")
        if self.generation_lock.locked():
            raise RuntimeError("لا يمكن تغيير المُرمِّز أثناء توليد نص.")
        info = inspect_tokenizer_bytes(data)
        if not info["valid"]:
            raise TokenizerRejected(info["reason"])
        if not info["verified"] and not force:
            raise TokenizerRejected(info["reason"], EXPECTED_TOKENIZER_SHA256, info["sha256"])
        target = self._tokenizer_target()
        target.write_bytes(data)
        return self._install_tokenizer(target, force=True, persist=False)

    def auto_tokenizer(self) -> dict:
        if self.generation_lock.locked():
            raise RuntimeError("لا يمكن تغيير المُرمِّز أثناء توليد نص.")
        found = auto_detect_tokenizer(self.app_dir)
        if found is None:
            raise FileNotFoundError(
                "لم يُعثر على tokenizer.json مطابق. ضعه في مجلد models/، "
                "أو حمّله من داخل arabic_gpt_export.zip."
            )
        data, source = found
        target = self._tokenizer_target()
        if not target.exists() or sha256_file(target) != sha256_bytes(data):
            target.write_bytes(data)
        info = self._install_tokenizer(target, force=True, persist=False)
        info["source"] = source
        self.tok_info["source"] = source
        return info

    # ---------------------------------------------------------------- status
    def status(self) -> dict:
        tok = dict(self.tok_info)
        if tok:
            tok.pop("expected_sha256", None)
        return {
            "state": self.state,
            "stage": self.stage,
            "error": self.error,
            "error_detail": self.error_detail.splitlines()[-6:] if self.error_detail else [],
            "device": self.device,
            "threads": torch.get_num_threads() if self.model is not None else self.threads,
            "cpu_count": os.cpu_count() or 1,
            "torch": torch.__version__,
            "model": dict(self.model_info),
            "tokenizer": tok,
            "expected_tokenizer_sha256": EXPECTED_TOKENIZER_SHA256,
            "busy": self.generation_lock.locked(),
            "loaded_at": self.loaded_at,
            "pid": os.getpid(),
        }

    # ------------------------------------------------------------------ stop
    def request_stop(self) -> bool:
        if self.busy:
            self.stop_event.set()
            return True
        return False

    def try_begin(self) -> bool:
        if not self.generation_lock.acquire(blocking=False):
            return False
        self.busy = True
        self.stop_event.clear()
        return True

    def end(self) -> None:
        self.busy = False
        self.stop_event.clear()
        try:
            self.generation_lock.release()
        except RuntimeError:
            pass

    # ----------------------------------------------------------- prompt build
    def build_prompt(self, messages: list[dict], mode: str, system: str = "",
                     max_new_tokens: int = 260) -> dict:
        if self.tokenizer is None:
            raise RuntimeError("tokenizer_missing")
        if mode not in MODES:
            mode = "chat"
        block = int(self.model_info.get("context") or 1024)
        budget = max(32, block - max(1, int(max_new_tokens)))
        system = _clean_text(system or "")

        clean_msgs = []
        for m in messages:
            role = m.get("role")
            content = _clean_text(str(m.get("content") or ""))
            if role in ("user", "assistant") and content:
                clean_msgs.append({"role": role, "content": content})
        if not clean_msgs or clean_msgs[-1]["role"] != "user":
            raise ValueError("آخر رسالة يجب أن تكون من المستخدم.")

        def render(subset: list[dict]) -> str:
            parts = []
            if system:
                parts.append(system)
            if mode == "chat":
                lines = []
                for m in subset:
                    label = "المستخدم" if m["role"] == "user" else "المساعد"
                    lines.append(f"{label}: {m['content']}")
                body = "\n".join(lines)
                parts.append(body + "\nالمساعد:")
            elif mode == "qa":
                lines = []
                for m in subset:
                    if m["role"] == "user":
                        lines.append(f"سؤال: {m['content']}")
                    else:
                        lines.append(f"الجواب: {m['content']}")
                body = "\n".join(lines)
                parts.append(body + "\nالجواب:")
            else:  # complete
                parts.append("\n\n".join(m["content"] for m in subset))
            return "\n\n".join(p for p in parts if p)

        dropped = 0
        subset = list(clean_msgs)
        prompt = render(subset)
        ids = self.tokenizer.encode(prompt).ids
        while len(ids) > budget - 1 and len(subset) > 1:
            subset.pop(0)
            dropped += 1
            while subset and subset[0]["role"] != "user":
                subset.pop(0)
            if not subset:
                subset = [clean_msgs[-1]]
            prompt = render(subset)
            ids = self.tokenizer.encode(prompt).ids

        truncated_tokens = 0
        if len(ids) > budget - 1:
            truncated_tokens = len(ids) - (budget - 1)
            ids = ids[-(budget - 1):]
            # Keep the prompt text in sync for the UI/stats when truncating hard.
            prompt = self.tokenizer.decode(ids, skip_special_tokens=True)
            if mode == "chat" and not prompt.endswith("المساعد:"):
                prompt = prompt + "\nالمساعد:"
            elif mode == "qa" and not prompt.endswith("الجواب:"):
                prompt = prompt + "\nالجواب:"

        ids = [self.eos_id] + ids
        if len(ids) > budget:
            ids = ids[-budget:]
        x = torch.tensor([ids], dtype=torch.long)
        return {
            "ids": x,
            "prompt": prompt,
            "prompt_tokens": len(ids),
            "budget": budget,
            "dropped_messages": dropped,
            "truncated_tokens": truncated_tokens,
            "context": block,
        }

    # --------------------------------------------------------------- generate
    def generate(self, messages: list[dict], mode: str = "chat", system: str = "",
                 params: dict | None = None):
        if self.tokenizer is None:
            raise RuntimeError("tokenizer_missing")
        if self.model is None:
            raise RuntimeError("model_not_loaded")

        p = {**DEFAULT_PARAMS, **(params or {})}
        temperature = max(0.0, min(2.0, float(p["temperature"])))
        top_p = max(0.0, min(1.0, float(p["top_p"])))
        top_k = max(0, min(500, int(p["top_k"])))
        rep_pen = max(1.0, min(2.0, float(p["repetition_penalty"])))
        max_new = max(1, min(768, int(p["max_new_tokens"])))
        ngram = max(0, min(10, int(p.get("no_repeat_ngram") or 0)))
        seed = p.get("seed")
        seed = int(seed) if seed not in (None, "", "null") else None

        built = self.build_prompt(messages, mode, system, max_new)
        x = built["ids"]
        block = built["context"]
        prompt_ids = x[0].tolist()
        max_new = min(max_new, block - len(prompt_ids))
        max_new = max(1, max_new)
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)
        else:
            gen.seed()

        if mode == "chat":
            stops = [
                "\nالمستخدم:", "\nالمستخدم :",
                "\nالمساعد:", "\nالمساعد :",
                "\nالمستخدم\n", "\nالمساعد\n",
            ]
        elif mode == "qa":
            stops = ["\nسؤال:", "\nالسؤال:", "\nالجواب:"]
        else:
            stops = ["\nالمستخدم:", "\nسؤال:"]
        stops += ["<|endoftext|>", "<|end|>", "<|user|>", "<|assistant|>", "<|system|>", "<|pad|>"]

        t_start = time.perf_counter()
        caches = [dict() for _ in self.model.blocks]
        with torch.inference_mode():
            logits, _ = self.model(x, caches=caches, start_pos=0, last_only=True)
        t_prefill = time.perf_counter() - t_start

        generated: list[int] = []
        sent = ""
        finish = "length"
        pos = len(prompt_ids)
        t_decode = 0.0

        yield {
            "type": "meta",
            "prompt_tokens": built["prompt_tokens"],
            "context": block,
            "max_new_tokens": max_new,
            "dropped_messages": built["dropped_messages"],
            "truncated_tokens": built["truncated_tokens"],
            "prompt_preview": built["prompt"][-600:],
        }

        with torch.inference_mode():
            for _step in range(max_new):
                if self.stop_event.is_set():
                    finish = "stopped"
                    break
                if pos >= block:
                    finish = "length"
                    break

                lg = logits[:, -1, :].float()

                if rep_pen != 1.0 and generated:
                    idx = torch.tensor(
                        sorted(set(generated)), dtype=torch.long, device=lg.device
                    )
                    sc = lg.index_select(1, idx)
                    lg.index_copy_(1, idx, torch.where(sc < 0, sc * rep_pen, sc / rep_pen))

                if ngram > 0:
                    seq = prompt_ids + generated
                    if len(seq) >= ngram:
                        prefix = tuple(seq[-(ngram - 1):]) if ngram > 1 else ()
                        banned: set[int] = set()
                        for i in range(len(seq) - ngram + 1):
                            if tuple(seq[i:i + ngram - 1]) == prefix:
                                banned.add(seq[i + ngram - 1])
                        if banned:
                            lg[0, list(banned)] = float("-inf")

                if temperature <= 0.0:
                    nxt = lg.argmax(-1, keepdim=True)
                else:
                    lg = lg / temperature
                    if top_k and top_k < lg.size(-1):
                        kth = torch.topk(lg, top_k)[0][:, -1:]
                        lg = lg.masked_fill(lg < kth, float("-inf"))
                    if 0.0 < top_p < 1.0:
                        sl, si = torch.sort(lg, descending=True)
                        probs = F.softmax(sl, -1)
                        cum = torch.cumsum(probs, -1) - probs
                        sl = sl.masked_fill(cum > top_p, float("-inf"))
                        lg = torch.full_like(lg, float("-inf")).scatter(1, si, sl)
                    probs = F.softmax(lg, -1)
                    nxt = torch.multinomial(probs, 1, generator=gen)

                token_id = int(nxt.item())
                if token_id == self.eos_id:
                    finish = "eos"
                    break

                generated.append(token_id)
                t1 = time.perf_counter()

                full = self.tokenizer.decode(generated, skip_special_tokens=True)
                hard_stop = None
                cut = len(full)
                for s in stops:
                    i = full.find(s)
                    if i > 0 and i < cut:
                        cut, hard_stop = i, s
                if hard_stop is not None:
                    full = full[:cut]
                    finish = "stop"
                full = TRAILING_SPECIAL_RE.sub("", full).rstrip()
                stable = full
                while stable.endswith("\ufffd"):
                    stable = stable[:-1]

                if stable != sent:
                    if stable.startswith(sent):
                        chunk = stable[len(sent):]
                        if chunk:
                            yield {"type": "delta", "text": chunk}
                    else:
                        yield {"type": "replace", "text": stable}
                    sent = stable

                t_decode += time.perf_counter() - t1

                if hard_stop is not None:
                    break
                if pos + 1 >= block:
                    finish = "length"
                    break

                logits, _ = self.model(
                    nxt, caches=caches, start_pos=pos, last_only=True
                )
                pos += 1

        elapsed = time.perf_counter() - t_start
        stats = {
            "prompt_tokens": built["prompt_tokens"],
            "completion_tokens": len(generated),
            "total_tokens": built["prompt_tokens"] + len(generated),
            "context": block,
            "prefill_ms": round(t_prefill * 1000, 1),
            "decode_ms": round(t_decode * 1000, 1),
            "elapsed_ms": round(elapsed * 1000, 1),
            "tokens_per_sec": round(len(generated) / max(1e-6, elapsed), 2),
            "finish_reason": finish,
            "dropped_messages": built["dropped_messages"],
            "truncated_tokens": built["truncated_tokens"],
        }
        yield {"type": "done", "text": sent, "stats": stats}
