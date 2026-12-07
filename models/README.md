# مجلد الأوزان

هذا المجلد يحوي مُرمِّز النموذج (متتبَّع في Git) والأوزان الكبيرة (غير متتبَّعة).

## ما الذي يجب أن يكون هنا؟

```text
models/
├── model_final_main.pt    # مطلوب للتشغيل (137.9MB) — غير متتبَّع
├── model.safetensors      # اختياري (137.9MB) — غير متتبَّع
├── tokenizer.json         # مطلوب (3.1MB) — متتبَّع
└── README.md
```

التطبيق يبحث تلقائيًا عن `models/model_final_main.pt` و`models/tokenizer.json`. يمكنك أيضًا تمرير مسارات مخصصة:

```bash
python app/app.py --model "D:/models/model_final_main.pt" --tokenizer "D:/models/tokenizer.json"
```

أو:

```bash
ARABIC_GPT_MODEL=/path/model_final_main.pt
ARABIC_GPT_TOKENIZER=/path/tokenizer.json
```

---

## كيف تحصل على الأوزان؟

الأوزان النهائية كانت في Google Drive داخل:

```text
MyDrive/Arabic_GPT_Runs/main_20261206_2101/model_final_main.pt
```

أو داخل:

```text
arabic_gpt_export.zip  →  model.safetensors + tokenizer.json + config/reports
```

إن لم تكن لديك نسخة، أعد إنتاجها من [`../training/`](../training/) أو اطلبها من مالك المشروع. لا تحاول تشغيل التطبيق دون الأوزان؛ سيعرض حالة `error` واضحة.

---

## البصمات

| الملف | SHA-256 |
|---|---|
| `model_final_main.pt` | `5bfa392ee60b5ff5db8986b40ee6ae63583c53a4b00f03edbff97f2570da6102` |
| `model.safetensors` | `16af7cf2732efb889c1b73ecf4b7d218e6158fa1ebb950b7563d9a3948df94fd` |
| `tokenizer.json` | `b6bba6319000c96c9c4d177ecc724473fadae481955873dd2f8095d8645eb9bb` |

تحقق سريع:

```bash
python scripts/verify_assets.py
python scripts/verify_assets.py --weights
```

`tokenizer.json` هو المُرمِّز الرسمي الوحيد المقبول؛ أي بصمة مختلفة تُرفض من الواجهة لمنع النص المشوّه.

---

## لماذا الأوزان خارج Git؟

GitHub يرفض الملفات التي تتجاوز 100MB في Git العادي، وحجم الأوزان 137.9MB لكل ملف. إبقاؤها خارج المستودع:

- يبقي الاستنساخ سريعًا.
- يمنع استهلاك حصة Git LFS.
- يفصل الكود عن الأصول الثنائية.

### خيار Git LFS (اختياري)

إن أردت رفع الأوزان لاحقًا:

```bash
git lfs install
git lfs track "models/*.pt" "models/*.safetensors"
git add .gitattributes
# .gitignore يستثني الأوزان افتراضيًا، لذا استخدم -f بعد مراجعة الحصة
git add -f models/model_final_main.pt models/model.safetensors
git commit -m "Add model weights via Git LFS"
git push
```

> تحقق من حصة التخزين والتحميل في حسابك قبل الرفع. المستودع الحالي لا يستخدم LFS.

---

## ملاحظات

- `model_final_main.pt` يحتوي الأوزان + `cfg` + بيانات الخطوة والتوكنات.
- `model.safetensors` نسخة أوزان بديلة؛ التطبيق الحالي لا يحمّلها افتراضيًا.
- `best.pt` (413MB) checkpoint كامل للاستئناف، وليس مطلوبًا للتشغيل.
- لا تعدّل `tokenizer.json` أو تعيد تسميته؛ التحقق يعتمد على البصمة والمحتوى.
