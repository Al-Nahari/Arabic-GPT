"""arabic_gpt.config — كل إعدادات المشروع في مكان واحد (قابلة للحفظ كـ JSON)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Optional


# ----------------------------------------------------------------------------
# المصادر
# ----------------------------------------------------------------------------
@dataclass
class SourceSpec:
    name: str
    kind: str = "hf"                  # "hf" (Hugging Face streaming) | "local" (ملفات محلية)
    repo: str = ""
    config: Optional[str] = None
    split: str = "train"
    data_files: Optional[str] = None
    text_key: str = "text"
    url_key: Optional[str] = "url"
    weight: float = 1.0               # حصة هذا المصدر من الجمع (تُطبَّع على المصادر المفعّلة)
    train_weight: Optional[float] = None   # وزن العينات أثناء التدريب (الافتراضي = weight)
    priority: int = 100               # الأقل أولًا: النسخة التي تبقى عند إزالة شبه التكرار
    enabled: bool = True
    gated: bool = False
    curated: bool = False             # مصدر منسَّق (ويكيبيديا...) أم ويب
    license_note: str = "راجع بطاقة المجموعة"
    path: str = ""                    # للمصادر المحلية: نمط glob
    notes: str = ""


def default_sources() -> list[SourceSpec]:
    """سجل المصادر. الأسماء والإعدادات تم التحقق منها من صفحات Hugging Face، لكنها قد تتغير:
    شغّل خلية الفحص (probe) قبل أي جمع كبير."""
    return [
        SourceSpec(
            name="wikipedia_ar", repo="wikimedia/wikipedia", config="20231101.ar",
            weight=0.06, priority=10, curated=True, url_key="url",
            license_note="CC BY-SA 3.0 + GFDL",
            notes="موسوعي عالي الجودة لكنه محدود الحجم؛ سيُكرَّر أكثر من مرة في التدريب."),
        SourceSpec(
            name="wikisource_ar", repo="wikimedia/wikisource", config="20231201.ar",
            weight=0.01, priority=11, curated=True, enabled=False,
            license_note="CC BY-SA / مجال عام حسب النص",
            notes="نصوص كتب ومصادر أولية؛ صغير. فعّله إن أردت مزيدًا من اللغة الفصحى الأدبية."),
        SourceSpec(
            name="fineweb2_arb", repo="HuggingFaceFW/fineweb-2", config="arb_Arab",
            weight=0.50, priority=20, license_note="ODC-By 1.0 + شروط Common Crawl",
            notes="ويب عربي فصيح، مُرشَّح ومُزال التكرار ضمن كل لقطة. حقول إضافية: language_score."),
        SourceSpec(
            name="hplt2_ara", repo="HPLT/HPLT2.0_cleaned", config="ara_Arab",
            weight=0.20, priority=30, license_note="CC0 للتجميع + شروط Common Crawl",
            notes="تجميع ويب مستقل عن FineWeb-2 (HPLT 2.0)؛ يتداخل معه جزئيًا فتتكفل المرحلة 7 بالتكرار."),
        SourceSpec(
            name="culturax_ar", repo="uonlp/CulturaX", config="ar", weight=0.15, priority=40,
            gated=True, license_note="يتبع شروط mC4 وOSCAR",
            notes="يتطلب قبول الشروط وHF_TOKEN. ويب عربي كبير (mC4 + OSCAR)."),
        SourceSpec(
            name="arabic101b", repo="ClusterlabAi/101_billion_arabic_words_dataset", weight=0.08,
            priority=50, license_note="Apache-2.0 (حسب بطاقة المجموعة)",
            notes="نصوص Common Crawl عربية مُنظَّفة؛ أُزيلت التشكيلات منها."),
        SourceSpec(
            name="aramix", repo="AdaMLLab/AraMix", config="minhash_deduped", weight=1.0, priority=60,
            enabled=False, license_note="مختلط: راجع المجموعات السبع المكوِّنة",
            notes="تجميع جاهز لسبع مجموعات عربية مع ترشيح وإزالة تكرار عابرة للمصادر. "
                  "فعّله *بدل* المصادر الويبية الأخرى وليس معها (وإلا ستعالج المحتوى نفسه مرتين)."),
        SourceSpec(
            name="local_files", kind="local", path="local_source/**/*", weight=0.02, priority=5,
            enabled=False, license_note="ملكك أنت", notes="ملفات txt/jsonl/csv/parquet محلية."),
    ]


# ----------------------------------------------------------------------------
# الجودة والتنظيف
# ----------------------------------------------------------------------------
@dataclass
class QualityConfig:
    # --- تنظيف ---
    strip_tatweel: bool = True
    strip_diacritics: bool = False        # حذف التشكيل (يقلل تشظي المفردات لكنه يفقد معلومة)
    scrub_pii: bool = True                # البريد الإلكتروني وIPv4 وأرقام الهاتف الدولية
    drop_boilerplate_lines: bool = True
    # --- أطوال ---
    min_chars: int = 300
    max_chars: int = 200_000              # فوقها نقتطع عند حد فقرة
    min_words: int = 50
    # --- العربية ---
    min_arabic_letters: int = 150
    min_arabic_alpha_ratio: float = 0.70  # الحروف العربية / كل الحروف
    min_arabic_char_ratio: float = 0.45   # الحروف العربية / كل المحارف غير المسافات
    max_persian_urdu_ratio: float = 0.03  # حروف فارسية/أردية مميزة / الحروف العربية
    min_language_score: Optional[float] = 0.0   # إن وُجد الحقل language_score
    # --- بنية النص ---
    min_mean_word_len: float = 2.5
    max_mean_word_len: float = 10.0
    max_symbol_word_ratio: float = 0.10
    max_bullet_line_ratio: float = 0.90
    max_ellipsis_line_ratio: float = 0.30
    min_line_punct_ratio: float = 0.10    # لا يُطبَّق إلا إن وُجدت ≥5 أسطر طويلة
    min_stopword_hits: int = 3
    # --- التكرار داخل الوثيقة (Gopher) ---
    max_dup_line_ratio: float = 0.30
    max_dup_line_char_ratio: float = 0.30
    top_ngram_limits: tuple = ((2, 0.20), (3, 0.18), (4, 0.16))
    dup_ngram_limits: tuple = ((5, 0.15), (7, 0.12), (10, 0.10))
    domain_blocklist: tuple = ()


@dataclass
class IngestConfig:
    shard_docs: int = 50_000
    shard_chars: int = 200_000_000
    batch_rows: int = 2_000
    num_workers: int = 0                 # 0 = عدد أنوية المعالج
    shuffle_buffer: int = 10_000         # 0 لتعطيل خلط البث
    max_retries: int = 8
    seed: int = 1234
    chars_per_token_est: float = 3.6     # تقدير أولي؛ يُعاير بعد تدريب المُرمِّز


@dataclass
class DedupConfig:
    enabled: bool = True
    num_perm: int = 112
    bands: int = 14                      # 14 × 8 → عتبة تشابه ≈ 0.72
    shingle: int = 5
    max_words: int = 3000                # نبصم أول 3000 كلمة فقط
    seed: int = 7


@dataclass
class TokenizerConfig:
    vocab_size: int = 32_768
    train_chars: int = 400_000_000
    min_frequency: int = 2
    shard_tokens: int = 100_000_000
    pad_to_multiple: int = 64


@dataclass
class ModelConfig:
    vocab_size: int = 32_768             # يُضبط تلقائيًا بعد تدريب المُرمِّز
    n_layer: int = 12
    n_embd: int = 768
    n_head: int = 12
    n_kv_head: int = 12                  # < n_head ⇒ Grouped-Query Attention
    block_size: int = 2048
    mlp_mult: float = 8 / 3
    multiple_of: int = 64
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    qk_norm: bool = True
    tie_embeddings: bool = True
    grad_checkpointing: bool = False

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def mlp_hidden(self) -> int:
        h = int(self.mlp_mult * self.n_embd)
        return self.multiple_of * math.ceil(h / self.multiple_of)

    def num_params(self) -> int:
        d, hd = self.n_embd, self.head_dim
        attn = d * (self.n_head + 2 * self.n_kv_head) * hd + self.n_head * hd * d
        if self.qk_norm:
            attn += 2 * hd
        mlp = 3 * d * self.mlp_hidden
        per_layer = attn + mlp + 2 * d
        emb = self.vocab_size * d * (1 if self.tie_embeddings else 2)
        return self.n_layer * per_layer + emb + d


@dataclass
class TrainConfig:
    train_tokens: int = 500_000_000
    global_batch_tokens: int = 131_072
    micro_batch_size: int = 4
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 200
    schedule: str = "cosine"             # "cosine" | "wsd"
    wsd_decay_frac: float = 0.2
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0
    eval_interval_steps: int = 250
    eval_tokens_per_source: int = 2_000_000
    ckpt_interval_steps: int = 500
    keep_last_ckpts: int = 2
    log_interval_steps: int = 10
    compile: bool = False
    dtype: str = "auto"                  # "auto" | "bf16" | "fp16" | "fp32"
    seed: int = 42
    resume: bool = True
    max_wall_hours: Optional[float] = None
    gpu_peak_tflops: Optional[float] = None   # لحساب MFU (مثلًا A100 bf16 ≈ 312، H100 ≈ 989، T4 fp16 ≈ 65)
    use_wandb: bool = False
    wandb_project: str = "arabic-gpt"
    prefetch: int = 4


# ----------------------------------------------------------------------------
# المشروع كله
# ----------------------------------------------------------------------------
@dataclass
class ProjectConfig:
    work_dir: str = "arabic_gpt_work"
    run_name: str = "main"               # يفصل Checkpoints والسجلات بين التجارب (مثل dryrun)
    preset: str = "t4"
    collect_tokens: int = 600_000_000    # هدف الجمع (قبل الترميز الفعلي)
    val_tokens: int = 10_000_000         # حجم التحقق (وكذلك الاختبار) بالرموز
    sources: list = field(default_factory=default_sources)
    quality: QualityConfig = field(default_factory=QualityConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    dedup: DedupConfig = field(default_factory=DedupConfig)
    tok: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # ---- مسارات ----
    @property
    def root(self) -> Path:
        return Path(self.work_dir)

    def path(self, *parts: str) -> Path:
        p = self.root.joinpath(*parts)
        return p

    @property
    def raw_dir(self): return self.path("data", "raw")
    @property
    def clean_dir(self): return self.path("data", "clean")
    @property
    def tokens_dir(self): return self.path("data", "tokens")
    @property
    def art_dir(self): return self.path("artifacts")
    @property
    def ckpt_dir(self): return self.path("checkpoints", self.run_name)
    @property
    def metrics_path(self): return self.path("reports", f"metrics_{self.run_name}.jsonl")
    @property
    def final_model_path(self): return self.path("artifacts", f"model_final_{self.run_name}.pt")
    @property
    def report_dir(self): return self.path("reports")

    def make_dirs(self):
        for p in (self.raw_dir, self.clean_dir, self.tokens_dir, self.art_dir, self.ckpt_dir, self.report_dir):
            p.mkdir(parents=True, exist_ok=True)

    @property
    def val_fraction(self) -> float:
        return min(0.05, self.val_tokens / max(1, self.collect_tokens))

    def active_sources(self) -> list[SourceSpec]:
        return [s for s in self.sources if s.enabled]

    # ---- (de)serialization ----
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path=None) -> Path:
        path = Path(path) if path else self.path("config.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def from_dict(cls, d: dict) -> "ProjectConfig":
        def build(klass, data):
            names = {f.name for f in fields(klass)}
            kwargs = {k: v for k, v in data.items() if k in names}
            for k in ("top_ngram_limits", "dup_ngram_limits", "betas", "domain_blocklist"):
                if k in kwargs and isinstance(kwargs[k], list):
                    kwargs[k] = tuple(tuple(x) if isinstance(x, list) else x for x in kwargs[k])
            return klass(**kwargs)
        d = dict(d)
        sources = [build(SourceSpec, s) for s in d.pop("sources", [])] or default_sources()
        sub = {n: build(k, d.pop(n)) for n, k in (("quality", QualityConfig), ("ingest", IngestConfig),
                                                  ("dedup", DedupConfig), ("tok", TokenizerConfig),
                                                  ("model", ModelConfig), ("train", TrainConfig)) if n in d}
        names = {f.name for f in fields(cls)}
        top = {k: v for k, v in d.items() if k in names}
        return cls(sources=sources, **sub, **top)

    @classmethod
    def load(cls, path) -> "ProjectConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ----------------------------------------------------------------------------
# إعدادات جاهزة: حجم النموذج + ميزانية البيانات + ميزانية التدريب
# ----------------------------------------------------------------------------
PRESETS: dict[str, dict] = {
    "smoke": dict(      # اختبار سلامة خط الأنابيب كاملًا في دقائق
        model=dict(n_layer=4, n_embd=384, n_head=6, n_kv_head=6, block_size=512),
        train=dict(micro_batch_size=8, global_batch_tokens=32_768, train_tokens=20_000_000, lr=1e-3,
                   warmup_steps=50, eval_interval_steps=100, ckpt_interval_steps=200,
                   eval_tokens_per_source=200_000),
        tok=dict(vocab_size=16_384, train_chars=40_000_000, shard_tokens=20_000_000),
        collect_tokens=30_000_000, val_tokens=1_500_000),
    "t4": dict(         # بطاقة T4 واحدة (16GB)، ≈ 35M معامل
        model=dict(n_layer=6, n_embd=512, n_head=8, n_kv_head=4, block_size=1024),
        train=dict(micro_batch_size=4, global_batch_tokens=131_072, train_tokens=500_000_000, lr=8e-4,
                   warmup_steps=200, gpu_peak_tflops=65.0, ckpt_interval_steps=100),
        tok=dict(vocab_size=32_768, train_chars=300_000_000),
        collect_tokens=600_000_000, val_tokens=8_000_000),
    "lecture": dict(    # يقارب مواصفات المحاضرة: 12 طبقة × 704 × 11 رأسًا، سياق 2048
        model=dict(n_layer=12, n_embd=704, n_head=11, n_kv_head=11, block_size=2048),
        train=dict(micro_batch_size=2, global_batch_tokens=262_144, train_tokens=2_000_000_000, lr=6e-4,
                   warmup_steps=300),
        tok=dict(vocab_size=32_768, train_chars=500_000_000),
        collect_tokens=2_400_000_000, val_tokens=15_000_000),
    "base350m": dict(   # ≈ 312M معامل — يحتاج A100/H100 (أو عدة بطاقات)
        model=dict(n_layer=24, n_embd=1024, n_head=16, n_kv_head=8, block_size=2048),
        train=dict(micro_batch_size=4, global_batch_tokens=524_288, train_tokens=10_000_000_000, lr=3e-4,
                   warmup_steps=500, compile=True, eval_interval_steps=500, ckpt_interval_steps=1000),
        tok=dict(vocab_size=32_768, train_chars=1_000_000_000),
        collect_tokens=12_000_000_000, val_tokens=40_000_000),
    "large1b": dict(    # ≈ 1.2B معامل — عدة بطاقات حديثة + تخزين كبير
        model=dict(n_layer=24, n_embd=2048, n_head=16, n_kv_head=8, block_size=2048),
        train=dict(micro_batch_size=2, global_batch_tokens=1_048_576, train_tokens=50_000_000_000, lr=2e-4,
                   warmup_steps=1000, compile=True, schedule="wsd", eval_interval_steps=1000,
                   ckpt_interval_steps=1000, keep_last_ckpts=1),
        tok=dict(vocab_size=49_152, train_chars=2_000_000_000),
        collect_tokens=60_000_000_000, val_tokens=80_000_000),
}


def make_config(preset: str = "t4", work_dir: str = "arabic_gpt_work", **overrides) -> ProjectConfig:
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {list(PRESETS)}")
    p = PRESETS[preset]
    cfg = ProjectConfig(work_dir=work_dir, preset=preset)
    for section in ("model", "train", "tok"):
        for k, v in p[section].items():
            setattr(getattr(cfg, section), k, v)
    cfg.collect_tokens = p["collect_tokens"]
    cfg.val_tokens = p["val_tokens"]
    cfg.model.vocab_size = cfg.tok.vocab_size
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def compute_budget(n_params: float, n_tokens: float, gpu_tflops: float, mfu: float = 0.40,
                   n_gpus: int = 1) -> dict:
    """قاعدة 6·N·D: عدد عمليات الفاصلة العائمة للتدريب ≈ 6 × المعاملات × الرموز."""
    flops = 6.0 * n_params * n_tokens
    eff = gpu_tflops * 1e12 * mfu * n_gpus
    secs = flops / eff
    return dict(flops=flops, hours=secs / 3600, days=secs / 86400,
                tokens_per_param=n_tokens / n_params)