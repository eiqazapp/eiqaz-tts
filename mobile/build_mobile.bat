@echo off
chcp 65001 >nul
REM ============================================================
REM  build_mobile.bat — بناء نماذج ONNX لنسخة الهاتف (أمر واحد)
REM  يجري كامل التهيئة والتحويل والتكميم والتحقق، ثم يطبع
REM  خطوات التشغيل من الهاتف. يعمل فوق نفس أدوات المستودع
REM  (inference\onnx) — لا يضيف أي ملفات جديدة بنفسه.
REM
REM  المتطلبات المسبقة:
REM    1) checkpoint الإنتاج في مكانه:
REM       inference\checkpoints\states_cont_180516.pth
REM    2) python -m pip install -r inference\requirements.txt
REM    3) python -m pip install -r inference\onnx\requirements-onnx.txt
REM ============================================================

cd /d "%~dp0.."
echo ============================================================
echo   [1/4] تصدير FP32 + فحص التكافؤ مقابل PyTorch ...
echo ============================================================
python inference\onnx\export_onnx.py
if errorlevel 1 goto :err

echo.
echo ============================================================
echo   [2/4] التكميم (FP16 / INT8 ديناميكي / INT8 ثابت) + القياس ...
echo ============================================================
python inference\onnx\quantize_onnx.py
if errorlevel 1 goto :err

echo.
echo ============================================================
echo   [3/4] توليد بيانات خط النص للمتصفح + مراجع التكافؤ ...
echo ============================================================
python inference\onnx\gen_textpipe_data.py
if errorlevel 1 goto :err

echo.
echo ============================================================
echo   [4/4] قياس أداء الخادم لكل نسخة ...
echo ============================================================
python inference\onnx\bench_onnx.py
if errorlevel 1 goto :err

echo.
REM ---- تحقق سريع أن مخرجات البناء في مكانها ---------------------
if not exist "web-exp\models\manifest.json" (
    echo [تحذير] لم أجد web-exp\models\manifest.json — راجع الرسائل أعلاه.
    goto :err
)
echo ============================================================
echo   اكتمل البناء بنجاح ✓  — النماذج في web-exp\models\
echo ============================================================
echo   شغّل الخادم من جذر المستودع:
echo       python mobile\serve.py
echo   ثم افتح من الهاتف (نفس Wi-Fi) رابط IP المطبوع:
echo       http://^<IP-الحاسوب^>:8779/mobile/
echo   خطوات كاملة بالتفصيل: mobile\README.md
echo ============================================================
goto :eof

:err
echo.
echo [فشل] راجع الرسالة أعلاه — الأغلب checkpoint مفقود أو مكتبة
echo غير مثبتة (راجع دليل التركيب inference\README_INSTALL_WINDOWS.md).
pause
exit /b 1
