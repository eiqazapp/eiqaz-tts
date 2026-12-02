#!/usr/bin/env bash
# ============================================================================
# run.sh — اختبارات تكافؤ منفذ Kotlin على JVM (بلا أندرويد/محاكي)
# ============================================================================
# يشغّل نفس fixtures اختبارات المتصفح ضد TextPipeline + CattTashkeel،
# ثم توليد E2E كامل (نص → mixertts_fp32.onnx → vocos22.onnx → WAV)
# بنفس استدعاءات التطبيق حرفيًا (بما فيها أشكال المدخلات السكالر).
#
# المتطلبات:
#   kotlinc في PATH (أو KOTLINC_DIR يشير لمجلد التوزيع)
#   + ملفا jars: org.json و onnxruntime (JVM) — يُنزّلهما السكربت إن غابا
#
# التشغيل:  bash android/tests/run.sh
# الخروج:   0 = PASS كامل (118 اختبارًا + E2E)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TOOLS="${TOOLS:-$HOME/.eiqaz-jvm-tools}"
mkdir -p "$TOOLS" /tmp/eq-classes

KOTLINC_BIN="$(command -v kotlinc || true)"
if [ -z "$KOTLINC_BIN" ]; then
  if [ -n "${KOTLINC_DIR:-}" ] && [ -x "$KOTLINC_DIR/bin/kotlinc" ]; then
    KOTLINC_BIN="$KOTLINC_DIR/bin/kotlinc"
  else
    echo "[خطأ] kotlinc غير موجود — ثبّت Kotlin compiler أو اضبط KOTLINC_DIR"
    exit 1
  fi
fi

fetch() {  # fetch <اسم> <رابط>
  [ -f "$TOOLS/$1" ] && return 0
  echo "== تنزيل $1 =="
  curl -sL -o "$TOOLS/$1" "$2"
}
fetch json-20240303.jar https://repo1.maven.org/maven2/org/json/json/20240303/json-20240303.jar
fetch onnxruntime-1.20.0.jar https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime/1.20.0/onnxruntime-1.20.0.jar

CP="$TOOLS/json-20240303.jar:$TOOLS/onnxruntime-1.20.0.jar"
STDLIB="$(dirname "$(command -v java)")"  # غير مستخدم — نأخذه من توزيعة kotlinc
KLIB="$(dirname "$KOTLINC_BIN")/../lib/kotlin-stdlib.jar"

echo "== ترجمة Kotlin (منفذ خط النص + الاختبارات) =="
"$KOTLINC_BIN" -cp "$CP" -d /tmp/eq-classes \
  "$ROOT/android/app/src/main/java/com/eiqaz/tts/TextPipeline.kt" \
  "$ROOT/android/app/src/main/java/com/eiqaz/tts/CattTashkeel.kt" \
  "$ROOT/android/tests/src/EiqazJvmTests.kt" 2>&1 | grep -v "warning:" || true

echo "== التشغيل =="
exec java -cp "/tmp/eq-classes:$CP:$KLIB" \
  com.eiqaz.tts.EiqazJvmTestsKt "$ROOT"
