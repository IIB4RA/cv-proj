# ReefVision — Stage 5 / Suhaib

## شو جهزنا؟
- `src/predict.py`: inference فقط (بدون تدريب). يستخدم الـ preprocess وSLIC + RF من الكود الحالي. الإعدادات المقفلة تطابق configs/final.json وStage 4: 1000 regions, compactness 20, LBP radius 1, 100 trees, depth 20, balanced, seed 42.
- `scripts/generate_examples.py`: يجهز 5 صور أصلية ونتائجها تلقائياً باستخدام نفس الموديل.
- `scripts/verify_examples.py`: يعيد التنبؤ ويقارن النتائج مع expected.
- `tests/test_predict.py`: اختبارات للمقاييس والألوان وحفظ الملفات وفحص نوع وإعدادات الموديل.
- `examples/`: خمس صور أصلية ونتائج فعلية، تم توليدها وإعادة التحقق منها.
- `STAGE5_CLEAN_ENVIRONMENT.md`: خطة وسجل اختبار clean environment وملاحظات للبراء.

ما عدلنا كود المراحل السابقة أو الـ README الأساسي أو نتائج الفريق.

## 1. جيب الموديل النهائي من الفريق
الـ ZIP من فرع Bara يحتوي `configs/final.json`، وفيه المسار الرسمي للموديل نفسه المستخدم في final_test.ipynb:
```text
outputs/slic_repro/slic_1000_c20_balanced/slic_rf.joblib
```
الموديل وصل وتم تشغيله فعلياً. انسخ نفس الملف للمسار المذكور داخل المشروع. لا تستخدم model.joblib الخاص بتجارب seeds كبديل، ولا تعيد التدريب. السكربت يقرأ final.json ويتأكد أن الإعدادات والـ preprocessing لم تتغير. إذا اضطررت لتحديد مسار مختلف، استخدم --model مع نسخة مطابقة من نفس الملف. الموديل لازم يكون موثوق من الفريق؛ لا تفتح ملفات joblib من مصادر مجهولة. Git يستثني الموديلات، لذلك البراء لازم يوثق طريقة توفيره للدكتور.

## 2. التشغيل من مجلد المشروع
استخدم بيئة Stage 4 المعتمدة، خصوصاً scikit-learn 1.7.1؛ الكود بيرفض نسخة scikit-learn مختلفة لتفادي تحميل غير متوافق.
بعد تفعيل البيئة وتثبيت المكتبات من requirements-inference.txt (لتشغيل النظام على CPU)، أو requirements.txt الكامل حسب README الفريق:

```bash
python -m unittest discover -s tests -v
python src/predict.py --image reef.jpg --output out/
```

بدّل reef.jpg بمسار صورة أصلية عندك. ممكن تحدد الموديل صراحة:
```bash
python src/predict.py --image reef.jpg --output out/ --model outputs/slic_repro/slic_1000_c20_balanced/slic_rf.joblib
```

لازم يكون مجلد output جديد أو فارغ. الناتج: mask.png، overlay.png، coverage.csv، labels.png، prediction_info.json.
التغطية هون نسبة كل فئة من **كل بكسلات الصورة** (524,288 pixel)، لأن المستخدم لا يعطي ground-truth؛ مش نفس تعريف coverage error المعتمد أثناء التقييم على البكسلات المعلّمة.

## 3. الأمثلة الخمسة
الأمثلة الخمسة موجودة ومكتملة الآن. للتحقق منها، نفّذ:
```bash
python scripts/verify_examples.py
```
لا تستخدم generate_examples على مجلد examples الحالي لأنه يحتوي على نتائج حقيقية محفوظة. لتجارب جديدة استخدم --examples examples_new. إذا عندك الداتا الأصلية في data/processed/، ممكن تولّد مجموعة ثانية:

```bash
python scripts/generate_examples.py --examples examples_new
python scripts/verify_examples.py --examples examples_new
```
السكربت يختار خمسة validation IDs مسبقاً، بدون لمس test. إذا الصورة الأصلية غير موجودة عندك اطلبها من الفريق أو مرّر 5 صور مأذون بها:
```bash
python scripts/generate_examples.py --examples examples_new --images image1.png image2.png image3.png image4.png image5.png
python scripts/verify_examples.py --examples examples_new
```
المجلد examples الحالي يحتوي 5 inputs و25 ملف output فعلي، بالإضافة إلى manifest.
إذا غيرت الصور أو الموديل لا تستبدل الأمثلة بصمت؛ استخدم `--examples examples_new` للمقارنة ونسّق مع الفريق.

## 4. Clean environment
بعد ما البراء يدمج التعليمات ويحدث README، اتبع STAGE5_CLEAN_ENVIRONMENT.md. لا تعتبره ناجح قبل ما تجرب repo جديد، البيئة الجديدة، الأمثلة الخمسة، والتقييم حسب README.

## 5. شو تم التحقق هنا؟
- تم تثبيت مكتبات inference المثبتة في requirements-inference.txt داخل venv جديد.
- نجحت 12 unit tests.
- تم تشغيل الموديل الفعلي المرفق على الصور الخمس validation_0000 إلى validation_0004.
- نجح verify_examples.py على كل الصور، بما فيها مطابقة masks وoverlays وcoverage CSV.
- نجح أمر predict.py لصورة واحدة، ونجحت evaluation.py --test وcoverage.py --test.
- السجلات موجودة في stage5_evidence/؛ مجلد colab لنتائج تشغيل صهيب، ومجلد independent_run للتحقق المستقل. الـ SHA-256 للموديل في independent_run/model_sha256.txt.

ما زال اختبار الـ clean clone النهائي حسب README بعد تحديثه واجب عليك، مع التقييم الكامل كما يوثقه البراء. هذه البيئة كانت fresh inference venv على نسخة الأرشيف وليس clone من GitHub بعد دمج الكل، ولم نثبت PyTorch/DeepLab أو نشغّل تقييم test كاملاً.

الموديل نفسه غير مضمن بهذا الـ patch (حجمه 180,885,613 بايت وهو مستبعد من Git). استعمل نفس الملف الذي بعثته، بدون تدريب جديد.

## 6. رفع شغلك على برانشك
هذه النسخة تحتوي نتائج تشغيلك على Colab بالمسارات الرسمية examples/، وليست نسخة كاملة من المشروع. فك الضغط داخل checkout لبرانشك فقط. ملف configs/final.json مرفق كما هو من البراء للتوافق؛ إذا صار عندكم config أحدث، نسق مع البراء قبل استبداله. لا ترفع الموديل الكبير أو الداتا الكاملة ولا تعمل push على main.

اختبر من جذر المشروع بعد تجهيز الموديل:
```bash
python scripts/verify_examples.py
```
احتفظ بالـ README الأصلي واطلب من البراء دمج تعليمات التنبؤ وتوفير الموديل واختبار clean clone النهائي.
