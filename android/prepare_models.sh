#!/usr/bin/env bash
# ============================================================================
# prepare_models.sh — تجهيز نماذج التطبيق داخل android assets (لينكس/ماك)
# ============================================================================
# ينسخ إلى android/app/src/main/assets/models/:
#   textpipe_data.json + vocos22.onnx + catt_eo.onnx + نسخ النموذج الصوتي
#   المطلوبة (الافتراضي: fp16 فقط — الأفضل للهاتف) ثم يتحقق من كل ملف.
#
# المتطلبات المسبقة (نفس بناء تجربة المتصفح):
#   1) checkpoint الإنتاج: inference/checkpoints/states_cont_180516.pth
#   2) python -m pip install -r inference/requirements.txt
#   3) python -m pip install -r inference/onnx/requirements-onnx.txt
#   4) python inference/onnx/export_onnx.py        (ينشئ mixertts_fp32.onnx)
#   5) python inference/onnx/quantize_onnx.py       (ينشئ fp16/int8dyn/static)
#
# الاستخدام:
#   bash android/prepare_models.sh                 # fp16 فقط (الافتراضي)
#   bash android/prepare_models.sh fp32            # المرجع الكامل
#   bash android/prepare_models.sh int8dyn          # الأصغر/الأسرع تخمينًا
#   bash android/prepare_models.sh all             # كل النسخ (APK أكبر)
#   bash android/prepare_models.sh fp16 fp32 int8dyn   # اختيار صريح متعدد
set -euo pipefail

VARIANT="${1:-fp16}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WEBEXP_MODELS="$ROOT/web-exp/models"
ASSETS="$ROOT/android/app/src/main/assets/models"
mkdir -p "$ASSETS"

need() {  # need <مسار> <وصف>
  if [ ! -f "$1" ]; then
    echo "[خطأ] الملف غير موجود: $1"
    echo "       $2"
    exit 1
  fi
}

# ---- 1) النموذج الصوتي (نسخة أو أكثر) -------------------------------------
declare -a ACOUSTIC=()
for v in "$@"; do case "$v" in
  all) ACOUSTIC+=(mixertts_fp16.onnx mixertts_fp32.onnx mixertts_int8dyn.onnx mixertts_int8static.onnx) ;;
  fp16|fp32|int8dyn|int8static) ACOUSTIC+=("mixertts_$v.onnx") ;;
  *) echo "[خطأ] نسخة غير معروفة: $v (المتاح: fp16 fp32 int8dyn int8static all)"; exit 1 ;;
esac; done
[ ${#ACOUSTIC[@]} -eq 0 ] && ACOUSTIC=(mixertts_fp16.onnx)

for f in "${ACOUSTIC[@]}"; do
  need "$WEBEXP_MODELS/$f" "شغّل أولًا: python inference/onnx/export_onnx.py ثم python inference/onnx/quantize_onnx.py من مجلد inference/"
done

# ---- 2) المُصوِّت والمُشكِّل وبيانات خط النص -------------------------------
need "$ROOT/inference/weights/vocos22.onnx" "مضمّن مع المستودع — لا يجب أن يفقد"
need "$ROOT/inference/lib/tts_arabic/data/catt_eo.onnx" "مضمّن مع المستودع — لا يجب أن يفقد"
need "$WEBEXP_MODELS/textpipe_data.json" "شغّل: python inference/onnx/gen_textpipe_data.py من مجلد inference/ (أو export_onnx.py يولّده)"
# مُصوِّت fp16 (نصف الحجم — تكافؤ PASS): يُنسخ إن وُجد من quantize_onnx.py
VOCOS_SRC="$ROOT/inference/weights/vocos22.onnx"
VOCOS_NAME="vocos22.onnx"
if [ -f "$WEBEXP_MODELS/vocos22_fp16.onnx" ]; then
  VOCOS_SRC="$WEBEXP_MODELS/vocos22_fp16.onnx"
  VOCOS_NAME="vocos22_fp16.onnx"
fi

# ---- 3) النسخ مع تحقق -----------------------------------------------------
copy() {  # copy <مصدر> <اسم>
  local src="$1"
  local name="$2"
  local dst="$ASSETS/$name"
  cp -f "$src" "$dst"
  local a b
  a=$(stat -c%s "$src" 2>/dev/null || stat -f%z "$src")
  b=$(stat -c%s "$dst" 2>/dev/null || stat -f%z "$dst")
  [ "$a" = "$b" ] || { echo "[خطأ] فشل نسخ $name"; exit 1; }
  printf '  %-28s %8.1f MB\n' "$name" "$(awk "BEGIN{print $a/1048576}")"
}

echo "== تجهيز نماذج تطبيق الأندرويد (assets/models) =="
for f in "${ACOUSTIC[@]}"; do copy "$WEBEXP_MODELS/$f" "$f"; done
copy "$VOCOS_SRC" "$VOCOS_NAME"
copy "$ROOT/inference/lib/tts_arabic/data/catt_eo.onnx" catt_eo.onnx
copy "$WEBEXP_MODELS/textpipe_data.json" textpipe_data.json

echo
echo "تم. المجموع: $(du -sh "$ASSETS" | cut -f1) — جاهز لبناء APK:"
echo "  cd android && ./gradlew assembleDebug"
echo "الـAPK يظهر في: android/app/build/outputs/apk/debug/app-debug.apk"
