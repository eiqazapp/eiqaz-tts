# محتوى هذا المجلد

هذا المجلد يُملأ بسكربت `android/prepare_models.sh` (أو `.bat`) قبل بناء APK
بثقل النماذج — **لا تُرفع النماذج إلى git** (انظر android/README.md):

    textpipe_data.json      — رموز خط النص وبيانات القاف (من web-exp/models)
    mixertts_fp16.onnx      — النموذج الصوتي (نسخة واحدة على الأقل)
    mixertts_fp32.onnx      — اختياري: يظهر بقائمة اختيار النموذج
    mixertts_int8dyn.onnx   — اختياري
    mixertts_int8static.onnx — اختياري
    vocos22.onnx            — المُصوِّت (من inference/weights)
    catt_eo.onnx            — المُشكِّل (من inference/lib/tts_arabic/data)

بدون هذه الملفات يُبنى التطبيق لكن يرفض التوليد برسالة واضحة.
