# المعمارية وتدفق العمل

يوثّق هذا الملف بنية النموذج، ومحرك الاستدلال، وواجهة الويب، وطريقة تدفق الرسائل من المتصفح إلى الرموز والعكس.

---

## 1. بنية النموذج

```text
Input token ids
      │
      ▼
Token Embedding (32,768 × 512، مربوطة بـ lm_head)
      │
      ▼
┌─────────────────────────────┐
│  × 6 × Transformer Block    │
│                             │
│  RMSNorm → Causal Self-Attn │
│           (RoPE + GQA)      │
│           + QK-Norm         │
│           ↓ residual        │
│  RMSNorm → SwiGLU MLP       │
│           ↓ residual        │
└─────────────────────────────┘
      │
      ▼
Final RMSNorm → lm_head (tied)
      │
      ▼
Logits (32,768)
```

### تفاصيل

| المكوّن | التنفيذ |
|---|---|
| Normalization | RMSNorm قبل الانتباه وقبل MLP |
| Positional encoding | RoPE بتردد أساسي 10,000 |
| Attention | Multi-Head مع GQA: 8 رؤوس استعلام و4 رؤوس KV |
| QK-Norm | تطبيع الاستعلام والمفتاح قبل حساب الانتباه |
| MLP | SwiGLU، البعد الداخلي محسوب من `mlp_mult=8/3` ومقرّب لمضاعفات 64 |
| Embeddings | مربوطة بين الإدخال و`lm_head` |
| KV-Cache | يُستخدم أثناء التوليد لتجنب إعادة حساب السياق |
| السياق | 1,024 رمزًا |

الملف [`app/model.py`](../app/model.py) نسخة مستقلة من البنية لا تعتمد على حزمة التدريب. الملف [`training/arabic_gpt/model.py`](../training/arabic_gpt/model.py) هو الأصل المستخدم في التدريب.

---

## 2. محرك الاستدلال

### 2.1 التحميل

```text
ChatEngine.load()
  ├─ torch.load(model_final_main.pt, map_location="cpu", weights_only=True)
  ├─ ModelConfig.from_dict(ckpt["cfg"]["model"])
  ├─ ArabicGPT(config) + load_state_dict(strict=True)
  ├─ model.eval() + تعطيل gradients
  ├─ ضبط threads
  └─ البحث عن tokenizer.json والتحقق منه
```

مسارات البحث:

1. `ARABIC_GPT_MODEL` / `ARABIC_GPT_TOKENIZER` إن وُجدا.
2. `models/model_final_main.pt` و`models/tokenizer.json`.
3. `app/model_final_main.pt` و`app/tokenizer.json`.
4. مجلدات سطح المكتب/التنزيلات القديمة عند الحاجة.

### 2.2 التحقق من المُرمِّز

قبل القبول:

- القراءة كـ HuggingFace tokenizer.
- حجم المفردات = 32,768.
- وجود الرموز الخاصة: `<|endoftext|>`, `<|pad|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`.
- مطابقة SHA-256 للبصمة:

```text
b6bba6319000c96c9c4d177ecc724473fadae481955873dd2f8095d8645eb9bb
```

إن فشل التحقق يُرفض الملف وتظهر لوحة الإضافة في الواجهة.

### 2.3 بناء المطالبة

| النمط | الصيغة |
|---|---|
| `chat` | `المستخدم: …` ثم `المساعد:` |
| `complete` | النص كما هو، مع فواصل أسطر |
| `qa` | `سؤال: …` ثم `الجواب:` |

الميزانية:

```text
budget = context - max_new_tokens
```

إذا تجاوزت المطالبة الميزانية تُحذف أقدم الرسائل، ثم تُقتطع الرموز الزائدة من البداية عند الضرورة. تُسبق المطالبة دائمًا بـ EOS.

### 2.4 أخذ العينات

- Temperature (0 = greedy).
- Top-K.
- Top-P (nucleus).
- Repetition penalty عبر `index_select` / `index_copy_`.
- منع تكرار n-gram اختياري.
- بذرة اختيارية.
- حدود الأمان: temperature ≤ 2.0، top_k ≤ 500، max_new_tokens ≤ 768.

### 2.5 البثّ والإيقاف

```text
meta  → إحصاءات المطالبة والسياق
delta → مقطع نصي جديد
replace → استبدال النص المرئي بالكامل (عند تراجع النص)
done  → النص النهائي + الإحصاءات
stop  → إيقاف تعاوني عبر threading.Event
```

التوليد يعمل داخل قفل واحد؛ لا يمكن تشغيل توليدين متزامنين. عند إغلاق الاتصال يُطلب الإيقاف تلقائيًا.

---

## 3. خادم Flask

| المسار | الوظيفة |
|---|---|
| `/` | تحميل `static/index.html` |
| `/api/status` | حالة المحرك، النموذج، المُرمِّز، busy |
| `/api/health` | فحص خفيف |
| `/api/chat` | SSE للتوليد |
| `/api/stop` | إشارة إيقاف |
| `/api/tokenizer` | رفع ملف أو مسار |
| `/api/tokenizer/auto` | بحث تلقائي |
| `/api/tokenizer/example` | بصمة ومصادر متوقعة |

الخادم يُشغّل التحميل في خيط منفصل عند أول طلب، ويمنع الطلبات أثناء التحميل أو الخطأ.

---

## 4. الواجهة

```text
static/index.html
  ├─ static/styles.css
  └─ static/js/
       ├─ util.js    — أدوات التنسيق والافتراضيات
       ├─ store.js   — الحالة والحفظ في localStorage
       ├─ render.js  — رسم الرسائل والإحصاءات والنوافذ
       ├─ chat.js    — الإرسال، البثّ، الإيقاف، إعادة التوليد
       └─ app.js     — الإقلاع، الحالة، الإعدادات، الاختصارات
```

- المحادثات تُحفظ محليًا في `localStorage` ولا تُرسل للخادم.
- SSE يُقرأ عبر `fetch` + `ReadableStream` لدعم الإيقاف.
- مقياس السياق يعرض `total_tokens / 1024`.
- الإحصاءات تُعرض بعد كل رد (سرعة، رموز، زمن).
- اختصارات: `Ctrl+K` محادثة جديدة، `Enter` إرسال، `Shift+Enter` سطر جديد.

---

## 5. مسار البيانات

```text
المستخدم يكتب رسالة
        │
        ▼
chat.js يجمع الرسائل والإعدادات
        │  POST /api/chat (JSON)
        ▼
app.py يتحقق وينظّف الرسائل
        │
        ▼
engine.generate()
  ├─ build_prompt()
  ├─ prefill
  ├─ sampling loop
  └─ SSE events
        │
        ▼
chat.js يحدّث الرسالة أثناء البثّ
        │
        ▼
render.js يعرض النص والإحصاءات
```

---

## 6. قرارات تصميمية

| القرار | السبب |
|---|---|
| Flask + SSE بدل WebSocket | أبسط، يكفي لتوليد أحادي الاتجاه، ويعمل خلف متصفحات عادية |
| تضمين `model.py` داخل التطبيق | تشغيل الواجهة دون تثبيت حزمة التدريب الثقيلة |
| التحقق الإلزامي من SHA | منع تشغيل مُرمِّز مختلف يُنتج نصًا مشوّهًا |
| فصل `engine.py` عن `app.py` | قابلية الاختبار وإعادة الاستخدام |
| حفظ المحادثات في المتصفح | خصوصية محلية وعدم إضافة قاعدة بيانات |
| إبقاء الأوزان خارج Git | حدود GitHub وحجم المستودع |
