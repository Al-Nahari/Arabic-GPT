"""arabic_gpt.arabic_text — تنظيف النص العربي وترشيح الوثائق (قواعد Gopher/C4 مُكيَّفة للعربية)."""
from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from collections import Counter
from typing import Optional

from .config import QualityConfig

# ----------------------------------------------------------------------------
# تعابير نمطية
# ----------------------------------------------------------------------------
ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3\u06D5\u06FA-\u06FF\u0750-\u077F\u08A0-\u08C9]")
PERSIAN_URDU_RE = re.compile(r"[\u067E\u0686\u0698\u06AF\u06A9\u06CC\u06C0\u06BE\u06C1\u06D2\u06BA\u0679\u0688\u0691\u06D3]")
ALPHA_RE = re.compile(r"[^\W\d_]")
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
INVISIBLE_RE = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2060-\u2069\uFEFF\u00AD]")
CONTROL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]")
HTML_TAG_RE = re.compile(r"<[^>\n]{1,300}>")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+|00)\d[\d\s\-()]{7,16}\d")
INLINE_SPACE_RE = re.compile(r"[ \t\u00A0\u1680\u2000-\u200A\u202F\u205F\u3000]+")
MANY_NEWLINES_RE = re.compile(r"\n{3,}")

STOPWORDS = frozenset("""
في من على إلى الى عن أن ان إن أو او ما لا هذا هذه ذلك تلك التي الذي الذين كان كانت يكون قد لم لن هو هي هم
كل بعد قبل بين حتى عند مع كما إذا اذا ثم لكن أي له لها به بها فيه فيها منه منها عليه عليها وقد وهو وفي ومن
وإن وأن وعلى وإلى ولا وما وهي وكان أيضا أيضاً هناك حيث عندما بسبب خلال ضمن لدى لذلك
""".split())

BOILERPLATE_PHRASES = (
    "javascript", "cookie", "lorem ipsum", "all rights reserved", "جميع الحقوق محفوظة", "حقوق النشر محفوظة",
    "سياسة الخصوصية", "شروط الاستخدام", "اشترك في النشرة", "اشترك في القائمة", "تابعنا على", "شارك على",
    "اقرأ أيضا", "اقرأ أيضاً", "اقرأ المزيد", "تسجيل الدخول", "كلمة المرور", "اترك تعليق", "اترك تعليقا",
    "اضغط هنا للاشتراك", "enable javascript", "click here",
)
STRIP_PUNCT = ".,;:!?()[]{}\"'«»،؛؟…-–—*"
END_PUNCT = (".", "!", "?", "؟", "…", ":", "؛", ";", "۔", '"', "»", ")", "”")
BULLET_CHARS = "•-*·▪●◦–—"
SYMBOL_CHARS = frozenset("#{}[]<>\\|~^_")


# ----------------------------------------------------------------------------
# التنظيف
# ----------------------------------------------------------------------------
def _is_boilerplate_line(line: str) -> bool:
    if not any(ch.isalnum() for ch in line):       # أسطر رموز فقط: ---- ، • • •
        return True
    if len(line) < 120:
        low = line.lower()
        return any(p in low for p in BOILERPLATE_PHRASES)
    return False


def clean_text(text: str, q: QualityConfig) -> str:
    """يوحّد Unicode، ويزيل الوسوم والروابط والمحارف الخفية، ويُبقي على الفقرات."""
    t = unicodedata.normalize("NFKC", text)          # يحوّل أشكال العرض العربية (FB50–FEFF) إلى حروف أساسية
    if "&" in t:
        t = html.unescape(t)
    t = INVISIBLE_RE.sub("", t)
    t = CONTROL_RE.sub(" ", t)
    if q.strip_tatweel:
        t = t.replace("\u0640", "")
    if q.strip_diacritics:
        t = DIACRITICS_RE.sub("", t)
    if "<" in t:
        t = HTML_TAG_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    if q.scrub_pii:
        t = EMAIL_RE.sub("email@example.com", t)
        t = IPV4_RE.sub("0.0.0.0", t)
        t = PHONE_RE.sub("+000000000000", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for raw in t.split("\n"):
        line = INLINE_SPACE_RE.sub(" ", raw).strip()
        if line and q.drop_boilerplate_lines and _is_boilerplate_line(line):
            continue
        lines.append(line)
    t = MANY_NEWLINES_RE.sub("\n\n", "\n".join(lines)).strip()
    return t


def truncate_at_paragraph(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text.rfind("\n\n", int(max_chars * 0.5), max_chars)
    if cut == -1:
        cut = text.rfind(" ", int(max_chars * 0.5), max_chars)
    return text[: cut if cut > 0 else max_chars].rstrip()


# ----------------------------------------------------------------------------
# الترشيح: يعيد سبب الرفض أو None
# ----------------------------------------------------------------------------
def _top_ngram_fraction(words: list, n: int, total_chars: int) -> float:
    grams = Counter(zip(*[words[i:] for i in range(n)]))
    if not grams:
        return 0.0
    gram, c = grams.most_common(1)[0]
    if c < 2:
        return 0.0
    return c * (sum(len(w) for w in gram) + n - 1) / max(1, total_chars)


def _dup_ngram_fraction(words: list, n: int, total_chars: int) -> float:
    """نسبة المحارف الواقعة داخل n-grams مكررة (التكرارات الثانية فصاعدًا، كما في Gopher)."""
    if len(words) < n + 1:
        return 0.0
    grams = list(zip(*[words[i:] for i in range(n)]))
    seen, covered_until, covered = set(), -1, 0
    for i, g in enumerate(grams):
        if g in seen:
            start = max(i, covered_until + 1)
            end = i + n - 1
            if end >= start:
                covered += sum(len(w) + 1 for w in words[start:end + 1])
                covered_until = end
        else:
            seen.add(g)
    return covered / max(1, total_chars)


def quality_reason(text: str, q: QualityConfig, language_score: Optional[float] = None,
                   url: Optional[str] = None) -> Optional[str]:
    n = len(text)
    if n < q.min_chars:
        return "too_short"
    if url and q.domain_blocklist and any(d in url for d in q.domain_blocklist):
        return "blocked_domain"
    if language_score is not None and q.min_language_score and language_score < q.min_language_score:
        return "low_language_score"

    n_ar = len(ARABIC_LETTER_RE.findall(text))
    if n_ar < q.min_arabic_letters:
        return "few_arabic_letters"
    n_alpha = max(1, len(ALPHA_RE.findall(text)))
    if n_ar / n_alpha < q.min_arabic_alpha_ratio:
        return "low_arabic_alpha_ratio"
    non_space = max(1, n - text.count(" ") - text.count("\n"))
    if n_ar / non_space < q.min_arabic_char_ratio:
        return "low_arabic_char_ratio"
    if len(PERSIAN_URDU_RE.findall(text)) / n_ar > q.max_persian_urdu_ratio:
        return "persian_or_urdu"

    words = text.split()
    nw = len(words)
    if nw < q.min_words:
        return "few_words"
    mean_len = sum(map(len, words)) / nw
    if not (q.min_mean_word_len <= mean_len <= q.max_mean_word_len):
        return "bad_mean_word_len"
    n_sym = sum(1 for ch in text if ch in SYMBOL_CHARS) + text.count("...") + text.count("…")
    if n_sym / nw > q.max_symbol_word_ratio:
        return "symbol_heavy"

    # كلمات الوظيفة: نص عربي طبيعي لا يخلو منها
    toks = {w.strip(STRIP_PUNCT) for w in words[:600]}
    if len(STOPWORDS & toks) < q.min_stopword_hits:
        return "few_stopwords"

    lines = [l for l in text.split("\n") if l]
    nl = len(lines)
    if nl >= 3:
        if sum(1 for l in lines if l[0] in BULLET_CHARS) / nl > q.max_bullet_line_ratio:
            return "bullet_heavy"
        if sum(1 for l in lines if l.endswith(("...", "…"))) / nl > q.max_ellipsis_line_ratio:
            return "ellipsis_heavy"
        long_lines = [l for l in lines if len(l.split()) >= 4]
        if len(long_lines) >= 5:
            punct = sum(1 for l in long_lines if l.endswith(END_PUNCT)) / len(long_lines)
            if punct < q.min_line_punct_ratio:
                return "few_terminal_punct"
        if nl >= 5:
            cnt = Counter(lines)
            dup_lines = sum(c - 1 for c in cnt.values() if c > 1)
            dup_chars = sum(len(l) * (c - 1) for l, c in cnt.items() if c > 1)
            if dup_lines / nl > q.max_dup_line_ratio:
                return "dup_lines"
            if dup_chars / n > q.max_dup_line_char_ratio:
                return "dup_line_chars"

    if nw >= 40:
        total_chars = sum(map(len, words)) + nw
        for ng, lim in q.top_ngram_limits:
            if _top_ngram_fraction(words, ng, total_chars) > lim:
                return f"top_{ng}gram"
        for ng, lim in q.dup_ngram_limits:
            if _dup_ngram_fraction(words, ng, total_chars) > lim:
                return f"dup_{ng}gram"
    return None


def text_hash64(text: str) -> int:
    d = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(d, "big", signed=True)


def process_document(raw: str, q: QualityConfig, language_score: Optional[float] = None,
                     url: Optional[str] = None):
    """يعيد ('ok', dict) أو ('reject', reason)."""
    if not isinstance(raw, str) or not raw:
        return "reject", "empty"
    text = clean_text(raw, q)
    text = truncate_at_paragraph(text, q.max_chars)
    reason = quality_reason(text, q, language_score, url)
    if reason:
        return "reject", reason
    return "ok", {
        "text": text, "url": url or "", "hash": text_hash64(text),
        "chars": len(text), "bytes": len(text.encode("utf-8")), "words": len(text.split()),
    }