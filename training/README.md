# دليل التدريب — Arabic GPT من الصفر

حزمة تدريب كاملة وقابلة للاستئناف لبناء نموذج لغة عربي سببي على Google Colab T4. هذه هي نفس الحزمة التي أنتجت `main_20261206_2101` (34.48M معامل، 499.9M توكن).

---

## المحتويات

```text
training/
├── arabic_gpt/            # الحزمة الأساسية
│   ├── config.py          # الإعدادات والميزانية
│   ├── sources.py         # مصادر Hugging Face / المحلية
│   ├── ingest.py          # الجمع والتنظيف والترشيح
│   ├── dedup.py           # MinHash LSH لإزالة التكرار
│   ├── tokenization.py    # تدريب BPE والتجميع في shards
│   ├── data.py            # أخذ العينات وقراءة النوافذ
│   ├── model.py           # البنية (RMSNorm/RoPE/GQA/SwiGLU)
│   ├── train.py           # حلقة التدريب والاستئناف
│   ├── evaluate.py        # التقييم والتوليد
│   └── arabic_text.py     # معالجة النص العربي وPII
├── notebooks/
│   └── Arabic_GPT_LargeScale_Internet_Training_v2.ipynb
├── scripts/
│   ├── backup_train.py    # نسخ احتياطي دوري إلى Drive
│   ├── bench_t4.py        # قياس أداء T4
│   └── bench_t4_fp16.py   # قياس fp16
├── config.json            # الإعدادات المؤرشفة للتشغيل النهائي
├── pipeline.py            # خط الأنابيب الكامل
├── check_env.py           # فحص البيئة
└── requirements.txt
```

---

## المتطلبات

- Python 3.10+
- CUDA (يُفضّل T4 16GB أو أفضل)
- الحزم في [`requirements.txt`](requirements.txt)
- مساحة تخزين كافية للبيانات (عشرات GB) وcheckpoints

```bash
python -m pip install -r training/requirements.txt
```

> على Colab، ثبّت الحزم بعد رفع الحزمة أو استنساخ المستودع. `check_env.py` يطبع إصدارات المكتبات للتشخيص.

---

## التشغيل السريع على Colab

1. ارفع مجلد `training/` أو استنسخ المستودع داخل الجلسة.
2. ثبّت المتطلبات.
3. افحص البيئة:

```bash
python training/check_env.py
```

4. شغّل خط الأنابيب:

```bash
python training/pipeline.py \
  --preset t4 \
  --scale 1.0 \
  --workdir /content/arabic_gpt_work \
  --run-name main \
  --tokenizer-chars 150000000 \
  --train-hours 6 \
  --max-wall-hours 10.5
```

يمكن ضبط الحزمة صراحةً:

```bash
export ARABIC_GPT_BUNDLE="$(pwd)/training"
python training/pipeline.py --preset t4 --workdir /content/arabic_gpt_work
```

> الدفتر [`notebooks/Arabic_GPT_LargeScale_Internet_Training_v2.ipynb`](notebooks/Arabic_GPT_LargeScale_Internet_Training_v2.ipynb) يحتوي النسخة الكاملة للجلسة، بما فيها تثبيت الحزم، ربط Drive، والاستئناف.

---

## مراحل خط الأنابيب

| المرحلة | ما تفعله | المخرجات |
|---|---|---|
| `probe` | فحص المصادر والتأكد من إمكانية الوصول | تقرير probe |
| `ingest` | تنزيل/بث النصوص، التنظيف، الترشيح، تقسيم shards | `raw/*.bin` + manifest |
| `dedup` | MinHash LSH (5-gram، 112 perm، 14 band) لإزالة التكرار | shards منقّاة + تقرير |
| `tokenizer` | تدريب BPE بحجم 32,768 على 150M حرف | `artifacts/tokenizer.json` |
| `pack` | ترميز النصوص وتجميعها في نوافذ 1024 | `train/`, `test/` |
| `manifest` | توثيق أحجام/بصمات shards | `manifest.json` |
| `data_backup` | نسخ احتياطي للبيانات إلى Drive | نسخة Drive |
| `dryrun` | فحص التحميل والخطوة الأولى | نجاح/فشل مبكر |
| `train` | تدريب مع استئناف وتقييم دوري | `checkpoints/main/best.pt` |
| `evaluate` | تقييم test + توليد + جودة | `test_eval.json`, `generation.json` |
| `export` | تصدير الأوزان والمُرمِّز والتقارير | `arabic_gpt_export.zip` |
| `drive` | نسخ النتائج إلى Google Drive | `MyDrive/Arabic_GPT_Runs/...` |

الحالة محفوظة في `pipeline_state.json`، وكل مرحلة تُعلَّم عند اكتمالها. إعادة التشغيل تستأنف من آخر مرحلة ناجحة.

---

## الإعدادات الفعلية للتشغيل النهائي

من [`config.json`](config.json):

| البند | القيمة |
|---|---|
| النموذج | 6 طبقات / 512 / 8 رؤوس (4 KV) / سياق 1024 |
| المفردات | 32,768 |
| collect_tokens | 600,000,000 |
| val_tokens | 8,000,000 |
| train_tokens | 499,908,608 |
| global_batch_tokens | 131,072 |
| micro_batch_size | 8 |
| lr | 8e-4 |
| schedule | cosine + warmup 200 |
| weight_decay | 0.1 |
| dtype | fp16 |
| seed | 42 |
| eval interval | كل 250 خطوة |
| checkpoint interval | كل 100 خطوة |
| max_wall_hours | 10.0 |

### المصادر

| المصدر | الحصة | الترخيص |
|---|---:|---|
| `HuggingFaceFW/fineweb-2` — `arb_Arab` | 0.50 | ODC-By 1.0 + شروط Common Crawl |
| `HPLT/HPLT2.0_cleaned` — `ara_Arab` | 0.20 | CC0 للتجميع + شروط Common Crawl |
| `wikimedia/wikipedia` — `20231101.ar` | 0.06 | CC BY-SA 3.0 + GFDL |
| `ClusterlabAi/101_billion_arabic_words_dataset` | 0.08 | Apache-2.0 |
| `uonlp/CulturaX` — `ar` | 0.15 | معطّل (يتطلب قبول الشروط وHF_TOKEN) |
| `AdaMLLab/AraMix` | 1.00 | معطّل (بديل للمصادر الويبية) |

المزيج الفعلي في التشغيل النهائي اقتصر على ثلاثة مصادر: FineWeb-2 + HPLT 2.0 + Wikipedia. راجع [`../docs/DATA_CARD.md`](../docs/DATA_CARD.md).

---

## المخرجات

```text
/content/arabic_gpt_work/
├── raw/                    # shards المصدر
├── dedup/                  # shards بعد إزالة التكرار
├── tokens/                 # train/test بعد الترميز
├── artifacts/
│   ├── tokenizer.json
│   ├── tokenizer_meta.json
│   └── manifest.json
├── checkpoints/main/
│   ├── best.pt
│   └── ckpt-00003814.pt
├── logs/
├── reports/
│   ├── RUN_SUMMARY.json
│   ├── test_eval.json
│   ├── generation.json
│   └── metrics_main.jsonl
└── arabic_gpt_export.zip
```

الملفات الصغيرة من هذه المخرجات موجودة في [`../artifacts/`](../artifacts/). الأوزان الكبيرة لا تُرفع إلى Git.

---

## إعادة إنتاج النتائج

1. استخدم نفس إصدارات المكتبات (سجّلها `check_env.py`).
2. استخدم نفس بذرة 42.
3. لا تغيّر المُرمِّز: البصمة `b6bba631…5eb9bb` إلزامية.
4. استخدم نفس manifest البيانات؛ أي تغيير في shards يغيّر النتائج.
5. قارن `val_loss` و`test_eval.json` و`generation.json` مع [`../docs/NOTEBOOK_RESULTS.md`](../docs/NOTEBOOK_RESULTS.md).

---

## النسخ الاحتياطي والاستئناف

- checkpoints تُكتب بشكل ذري (ملف مؤقت ثم `os.replace`).
- `latest.json` يشير إلى آخر checkpoint مكتمل.
- [`scripts/backup_train.py`](scripts/backup_train.py) ينسخ أحدث checkpoint والتقارير إلى Drive كل 45 ثانية افتراضيًا.
- للاستئناف: أعد تشغيل `pipeline.py` بنفس `--workdir` و`--run-name`؛ سيجد الحالة ويكمل.

```bash
python training/scripts/backup_train.py
```

المتغيرات: `WORK`, `RUN_NAME`, `DRIVE_ROOT`, `BACKUP_INTERVAL`.

---

## ملاحظات مهمة

- لا تُضف epochs على نفس البيانات الحالية؛ 0.96 epoch تعني أن النموذج رأى كل توكن مرة تقريبًا. العائد من التكرار هامشي ويؤدي إلى حفظ لا تعميم.
- أزل التكرار العابر للمصادر قبل أي مزيج جديد؛ معظم المصادر الويبية مشتقة من Common Crawl وتتداخل بشدة.
- لا تبدأ SFT قبل تنظيف بيانات التعليمات وإزالة تلوث مجموعات التقييم.
- راجع [`../docs/ROADMAP.md`](../docs/ROADMAP.md) للخطة التالية (350M / 7B ثم SFT/DPO).
