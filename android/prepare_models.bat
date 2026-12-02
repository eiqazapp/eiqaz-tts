@echo off
chcp 65001 >nul
REM ============================================================
REM  prepare_models.bat — تجهيز نماذج التطبيق داخل android assets
REM  (ويندوز — نفس منطق prepare_models.sh)
REM
REM  الاستخدام (من جذر المستودع):
REM     android\prepare_models.bat            (fp16 — الافتراضي)
REM     android\prepare_models.bat fp32
REM     android\prepare_models.bat int8dyn
REM     android\prepare_models.bat all
REM ============================================================
setlocal enabledelayedexpansion

set VARIANT=%1
if "%VARIANT%"=="" set VARIANT=fp16

set "ROOT=%~dp0.."
set "WEBEXP=%ROOT%\web-exp\models"
set "ASSETS=%ROOT%\android\app\src\main\assets\models"
if not exist "%ASSETS%" mkdir "%ASSETS%"

if /i "%VARIANT%"=="all" (
  set ACOUSTIC=mixertts_fp16.onnx mixertts_fp32.onnx mixertts_int8dyn.onnx mixertts_int8static.onnx
) else if /i "%VARIANT%"=="fp16" (
  set ACOUSTIC=mixertts_fp16.onnx
) else if /i "%VARIANT%"=="fp32" (
  set ACOUSTIC=mixertts_fp32.onnx
) else if /i "%VARIANT%"=="int8dyn" (
  set ACOUSTIC=mixertts_int8dyn.onnx
) else if /i "%VARIANT%"=="int8static" (
  set ACOUSTIC=mixertts_int8static.onnx
) else (
  echo [خطأ] نسخة غير معروفة: %VARIANT% — المتاح: fp16 fp32 int8dyn int8static all
  exit /b 1
)

if not exist "%WEBEXP%\mixertts_fp32.onnx" (
  echo [خطأ] mixertts_fp32.onnx غير موجود في web-exp\models
  echo        شغّل أولًا من مجلد inference:
  echo          python onnx\export_onnx.py
  echo          python onnx\quantize_onnx.py
  exit /b 1
)
if not exist "%ROOT%\inference\weights\vocos22.onnx" (
  echo [خطأ] vocos22.onnx غير موجود — يجب أن يأتي مع المستودع
  exit /b 1
)
if not exist "%ROOT%\inference\lib\tts_arabic\data\catt_eo.onnx" (
  echo [خطأ] catt_eo.onnx غير موجود — يجب أن يأتي مع المستودع
  exit /b 1
)
if not exist "%WEBEXP%\textpipe_data.json" (
  echo [خطأ] textpipe_data.json غير موجود في web-exp\models
  echo        شغّل: python onnx\gen_textpipe_data.py  من مجلد inference
  exit /b 1
)

echo == تجهيز نماذج تطبيق الأندرويد (assets\models) ==
for %%f in (%ACOUSTIC%) do (
  if not exist "%WEBEXP%\%%f" (
    echo [خطأ] %%f غير موجود — شغّل quantize_onnx.py أولًا
    exit /b 1
  )
  copy /y "%WEBEXP%\%%f" "%ASSETS%\%%f" >nul
  echo   %%f — تم النسخ
)
REM مُصوِّت fp16 (نصف الحجم) إن وُجد من quantize_onnx.py، وإلا الأصلي
if exist "%WEBEXP%\vocos22_fp16.onnx" (
  copy /y "%WEBEXP%\vocos22_fp16.onnx" "%ASSETS%\vocos22_fp16.onnx" >nul
  echo   vocos22_fp16.onnx — تم النسخ
) else (
  copy /y "%ROOT%\inference\weights\vocos22.onnx" "%ASSETS%\vocos22.onnx" >nul
  echo   vocos22.onnx — تم النسخ
)
copy /y "%ROOT%\inference\lib\tts_arabic\data\catt_eo.onnx" "%ASSETS%\catt_eo.onnx" >nul
echo   catt_eo.onnx — تم النسخ
copy /y "%WEBEXP%\textpipe_data.json" "%ASSETS%\textpipe_data.json" >nul
echo   textpipe_data.json — تم النسخ

echo.
echo تم. جاهز لبناء APK:
echo   cd android ^&^& gradlew.bat assembleDebug
echo الـAPK يظهر في: android\app\build\outputs\apk\debug\app-debug.apk
endlocal
