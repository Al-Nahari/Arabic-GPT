# المساهمة في Arabic GPT

شكرًا لاهتمامك. هذا مشروع بحثي صغير، وأي تحسين موثّق وقابل للاختبار مرحّب به.

## قبل البدء

- افتح Issue لوصف المشكلة أو الاقتراح قبل التغييرات الكبيرة.
- لا ترفع أوزانًا (`*.pt`, `*.safetensors`) أو بيانات خام أو checkpoints أو مفاتيح/توكنات.
- حافظ على خصوصية التشغيل المحلي: لا تُضف تتبّعًا أو خدمات خارجية إلى الواجهة.

## بيئة التطوير

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

python -m pip install -r requirements.txt
python app/app.py --port 7861
```

اختبارات سريعة لا تحتاج torch:

```bash
python -m unittest discover -s tests -v
python scripts/verify_assets.py
```

فحص الصياغة:

```bash
python -m compileall -q app training scripts tests
node --check app/static/js/app.js
```

## قواعد الكود

- Python 3.10+، type hints حيث أمكن، وتنسيق متسق مع الملفات المحيطة.
- JavaScript بدون إطار عمل، مع الحفاظ على فصل `util/store/render/chat/app`.
- رسائل الواجهة بالعربية، وأسماء المتغيرات/الدوال بالإنجليزية.
- لا تغيّر صيغة SSE أو أسماء حقول API دون تحديث الوثائق والواجهة معًا.
- أي تغيير في المُرمِّز يتطلب تحديث البصمة في `engine.py` و`models/README.md` والاختبارات.

## Pull Request

1. أنشئ فرعًا وصفيًا: `feat/...` أو `fix/...`.
2. أرفق ما يثبت أن التغيير يعمل (لقطة، سجل اختبار، أو أمر إعادة إنتاج).
3. حدّث الوثائق ذات الصلة (`README.md`, `docs/`, `app/README.md`).
4. تأكد من نجاح CI ومن عدم إضافة ملفات كبيرة.

## الترخيص

بإرسال مساهمة فإنك توافق على نشرها تحت ترخيص MIT الخاص بالكود. الأوزان والبيانات تبقى تحت شروط مصادرها.
