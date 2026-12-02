package com.eiqaz.tts

/*
 * EiqazJvmTests.kt — اختبارات تكافؤ منفذ Kotlin على JVM (بلا أندرويد)
 * ===========================================================================
 * يشغّل نفس fixtures اختبارات المتصفح (ملفات web-exp/tests) ضد منفذ
 * Kotlin (TextPipeline + CattTashkeel):
 *   1) expected_normalize.json — تطبيع النص (40 حالة)
 *   2) expected_dialect.json   — كشف اللهجة (23 حالة: dialect/scores)
 *   3) expected_tokens.json    — المسار الكامل manual → توكنز → ids (38)
 *   4) expected_catt.json      — التشكيل عبر catt_eo.onnx حقيقي (17)
 *   5) توليد كامل E2E: نص → توكنز → mixertts_fp32.onnx → vocos22.onnx
 *      → ملف WAV (تحقق من الأشكال القياسية للمدخلات العددية: pace/speaker
 *      سكالر []، وdenoise [1]) — نفس استدعاءات تطبيق الأندرويد حرفيًا.
 *
 * التشغيل (من جذر المستودع):  bash android/tests/run.sh
 * الخروج: 0 = PASS كامل، 1 = يوجد فشل.
 */

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.LongBuffer
import java.nio.file.Files
import java.nio.file.Path

private var passCount = 0
private var failCount = 0

private fun pass(id: String) {
    passCount++
}
private fun fail(id: String, detail: String) {
    failCount++
    println("FAIL  $id — $detail")
}

class OrtCattRunner(private val env: OrtEnvironment,
                    private val session: OrtSession) : CattRunner {
    override fun run(inputIds: LongArray): CattLogits {
        val tensor = OnnxTensor.createTensor(
            env, LongBuffer.wrap(inputIds),
            longArrayOf(1, inputIds.size.toLong()))
        tensor.use {
            session.run(mapOf("in_token_ids" to it)).use { res ->
                val out = res.get("out_token_ids").get() as OnnxTensor
                val shape = out.info.shape   // [1, T, nTags]
                val t = shape[1].toInt()
                val n = shape[2].toInt()
                val fb = out.floatBuffer
                val data = FloatArray(t * n)
                fb.get(data)
                return CattLogits(data, t, n)
            }
        }
    }
}

fun main(args: Array<String>) {
    val repo = args.getOrNull(0)
        ?: "/home/z/my-project/eiqaz-tts"
    val data = TextPipeData.fromJsonText(
        Files.readString(Path.of(repo, "web-exp", "models", "textpipe_data.json")))
    val tp = TextPipeline(data)

    println("=== 1) تطبيع النص (expected_normalize.json) ===")
    val normFix = JSONArray(Files.readString(
        Path.of(repo, "web-exp", "tests", "expected_normalize.json")))
    for (i in 0 until normFix.length()) {
        val c = normFix.getJSONObject(i)
        if (c.has("error")) { continue }
        val raw = c.getString("raw")
        val dialect = c.optString("dialect", "egy")
        val id = "norm[$i] $raw"
        try {
            val got = tp.normalizeText(raw, dialect)
            if (got == c.getString("normalized")) pass(id)
            else fail(id, "got=\"$got\" expected=\"${c.getString("normalized")}\"")
        } catch (e: Exception) { fail(id, "exception: $e") }
    }
    println("   pass=$passCount fail=$failCount")

    println("=== 2) كشف اللهجة (expected_dialect.json) ===")
    val p0 = passCount; val f0 = failCount
    val dialectFix = JSONArray(Files.readString(
        Path.of(repo, "web-exp", "tests", "expected_dialect.json")))
    for (i in 0 until dialectFix.length()) {
        val c = dialectFix.getJSONObject(i)
        if (c.has("error")) { continue }
        val text = c.getString("text")
        val id = "dialect[$i] ${text.take(24)}"
        try {
            val got = tp.detectDialect(text)
            if (got.dialect == c.getString("dialect")
                && got.egyScore == c.getInt("egy_score")
                && got.msaScore == c.getInt("msa_score")
            ) pass(id)
            else fail(id, "py=${c.getString("dialect")}/${c.getInt("egy_score")}"
                + "/${c.getInt("msa_score")} kt=${got.dialect}/${got.egyScore}/${got.msaScore}")
        } catch (e: Exception) { fail(id, "exception: $e") }
    }
    println("   pass=${passCount - p0} fail=${failCount - f0}")

    println("=== 3) التوكنز الكاملة manual (expected_tokens.json) ===")
    val p1 = passCount; val f1 = failCount
    val tokFix = JSONArray(Files.readString(
        Path.of(repo, "web-exp", "tests", "expected_tokens.json")))
    for (i in 0 until tokFix.length()) {
        val c = tokFix.getJSONObject(i)
        if (c.has("error")) { continue }
        val text = c.getString("text")
        val dialect = c.getString("dialect")
        val id = "tokens[${c.optString("id", i.toString())}] ${text.take(24)}"
        try {
            val res = tp.prepareTextRich(text, "manual", dialect, null)
            val toks = if (dialect == "msa") tp.toksMs(res.text) else tp.toksEgy(res.text)
            val ids = tp.tokensToIds(toks)
            val expected = c.getJSONArray("ids").let { a ->
                List(a.length()) { a.getInt(it) }
            }
            if (ids == expected) pass(id)
            else fail(id, "ids mismatch\n  got=${ids.joinToString(",")}"
                + "\n  exp=${expected.joinToString(",")}")
        } catch (e: Exception) { fail(id, "exception: $e") }
    }
    println("   pass=${passCount - p1} fail=${failCount - f1}")

    println("=== 4) التشكيل catt_eo.onnx حقيقي (expected_catt.json) ===")
    val p2 = passCount; val f2 = failCount
    val cattModel = Path.of(repo, "inference", "lib", "tts_arabic", "data", "catt_eo.onnx")
    if (!Files.exists(cattModel)) {
        println("   (تخطي — catt_eo.onnx غير موجود)")
    } else {
        val env = OrtEnvironment.getEnvironment()
        OrtSession.SessionOptions().use { opts ->
            env.createSession(cattModel.toString(), opts).use { session ->
                val runner = OrtCattRunner(env, session)
                val catt = CattTashkeel()
                val cattFix = JSONArray(Files.readString(
                    Path.of(repo, "web-exp", "tests", "expected_catt.json")))
                for (i in 0 until cattFix.length()) {
                    val c = cattFix.getJSONObject(i)
                    if (c.has("error")) { continue }
                    val text = c.getString("text")
                    val id = "catt[${c.optString("id", i.toString())}] ${text.take(24)}"
                    try {
                        val got = catt.predict(runner, text)
                        if (got == c.getString("vocalized")) pass(id)
                        else fail(id, "got=\"$got\" expected=\"${c.getString("vocalized")}\"")
                    } catch (e: Exception) { fail(id, "exception: $e") }
                }
            }
        }
    }
    println("   pass=${passCount - p2} fail=${failCount - f2}")

    println("=== 5) توليد E2E (mixertts → vocos → WAV) ===")
    val e2eCases = listOfNotNull(
        "mixertts_fp32.onnx" to "vocos22.onnx",
        // نسخ الهاتف المفضلة (تُبنى بـ quantize_onnx.py): fp16 صوتيًا ومُصوِّتًا
        if (Files.exists(Path.of(repo, "web-exp", "models", "mixertts_fp16.onnx")))
            "mixertts_fp16.onnx" to
                (if (Files.exists(Path.of(repo, "web-exp", "models", "vocos22_fp16.onnx")))
                    "vocos22_fp16.onnx" else "vocos22.onnx") else null,
    )
    for ((mixName, vocName) in e2eCases) {
    val mixerModel = Path.of(repo, "web-exp", "models", mixName)
    val vocosModel = when {
        vocName.startsWith("vocos") -> Path.of(repo, "web-exp", "models", vocName)
        else -> Path.of(repo, "inference", "weights", "vocos22.onnx")
    }
    println("---- [$mixName + $vocName] ----")
    if (!Files.exists(mixerModel)) {
        println("   (تخطي — $mixName غير مبني بعد)")
    } else {
        val env = OrtEnvironment.getEnvironment()
        OrtSession.SessionOptions().use { mopts ->
            env.createSession(mixerModel.toString(), mopts).use { mix ->
                OrtSession.SessionOptions().use { vopts ->
                    env.createSession(vocosModel.toString(), vopts).use { voc ->
                        // أسماء المدخلات/المخرجات — طباعة للتوثيق
                        println("   mixer inputs : "
                            + mix.inputNames.toList().joinToString(", "))
                        println("   mixer outputs: "
                            + mix.outputNames.toList().joinToString(", "))
                        println("   vocos inputs : "
                            + voc.inputNames.toList().joinToString(", "))
                        println("   vocos outputs: "
                            + voc.outputNames.toList().joinToString(", "))

                        val text = "دلوقتي هنبدأ الدرس يا عمر."
                        val speaker = 0L
                        val pace = 1.0f
                        val denoise = 0.005f
                        val cattRunner = if (Files.exists(cattModel)) {
                            OrtSession.SessionOptions().use { co ->
                                val s = env.createSession(cattModel.toString(), co)
                                OrtCattRunner(env, s)
                            }
                        } else null
                        val catt = CattTashkeel()

                        val t0 = System.nanoTime()
                        val cattFn: ((String) -> String)? = cattRunner?.let { r ->
                            { t: String -> catt.predict(r, t) }
                        }
                        val res = tp.prepareTextRich(text, "auto", "egy", cattFn)
                        val toks = tp.toksEgy(res.text)
                        val ids = tp.tokensToIds(toks)
                        val t1 = System.nanoTime()
                        println("   prepared: ${res.text}")
                        println("   nTokens=${ids.size} (تشفير ${((t1 - t0) / 1e6).toInt()}ms)")

                        val textT = OnnxTensor.createTensor(
                            env, LongBuffer.wrap(ids.map { it.toLong() }.toLongArray()),
                            longArrayOf(1, ids.size.toLong()))
                        // ⚠️ نفس أشكال تطبيق الأندرويد: سكالر [] للسرعة والمتحدث
                        val paceT = OnnxTensor.createTensor(
                            env, java.nio.FloatBuffer.wrap(floatArrayOf(pace)),
                            longArrayOf())
                        val spkT = OnnxTensor.createTensor(
                            env, LongBuffer.wrap(longArrayOf(speaker)),
                            longArrayOf())
                        val t2 = System.nanoTime()
                        val melRes = mix.run(mapOf(
                            "text" to textT, "pace" to paceT, "speaker" to spkT))
                        val t3 = System.nanoTime()
                        val mel = melRes.get("mel").get() as OnnxTensor
                        println("   mel dims=${mel.info.shape.toList()}"
                            + " (mel ${((t3 - t2) / 1e6).toInt()}ms)")

                        val denT = OnnxTensor.createTensor(
                            env, java.nio.FloatBuffer.wrap(floatArrayOf(denoise)),
                            longArrayOf(1))
                        val t4 = System.nanoTime()
                        val wavRes = voc.run(mapOf("mel_spec" to mel, "denoise" to denT))
                        val t5 = System.nanoTime()
                        val wavTensor = wavRes.iterator().next().value as OnnxTensor
                        val shape = wavTensor.info.shape
                        val total = shape.fold(1L) { a, b -> a * b }.toInt()
                        val fb = wavTensor.floatBuffer
                        val wave = FloatArray(total)
                        fb.get(wave)
                        println("   wave shape=${shape.toList()} n=$total"
                            + " (vocos ${((t5 - t4) / 1e6).toInt()}ms)")

                        var peak = 0f
                        var energy = 0.0
                        for (s in wave) {
                            peak = maxOf(peak, kotlin.math.abs(s))
                            energy += (s * s).toDouble()
                        }
                        val rms = kotlin.math.sqrt(energy / wave.size)
                        val audioS = wave.size / 22050.0
                        val genS = (t5 - t0) / 1e9
                        println("   audio=${"%.2f".format(audioS)}s peak=$peak rms=$rms")
                        println("   RTF=${"%.3f".format(genS / audioS)}")
                        check(peak > 0.05f) { "الموجة صامتة!" }

                        // حفظ WAV للفحص السمعي
                        val wavFile = File("/tmp/eiqaz_jvm_e2e.wav")
                        writeWav(wave, wavFile)
                        println("   WAV: ${wavFile.absolutePath} (${wavFile.length()} B)")

                        wavRes.close()
                        melRes.close()
                        textT.close(); paceT.close(); spkT.close(); denT.close()
                    }
                }
            }
        }
    }
    }   // ← إغلاق حلقة e2eCases

    println()
    println("النتيجة النهائية: pass=$passCount fail=$failCount "
        + if (failCount == 0) "— PASS كامل ✓" else "— يوجد فشل ✗")
    if (failCount > 0) kotlin.system.exitProcess(1)
}

fun writeWav(wave: FloatArray, out: File) {
    val n = wave.size
    val buf = java.nio.ByteBuffer.allocate(44 + n * 2)
    buf.order(java.nio.ByteOrder.LITTLE_ENDIAN)
    fun s(o: Int, v: String) { for (i in v.indices) buf.put(o + i, v[i].code.toByte()) }
    s(0, "RIFF"); buf.putInt(4, 36 + n * 2); s(8, "WAVE")
    s(12, "fmt "); buf.putInt(16, 16); buf.putShort(20, 1)
    buf.putShort(22, 1); buf.putInt(24, 22050)
    buf.putInt(28, 22050 * 2); buf.putShort(32, 2); buf.putShort(34, 16)
    s(36, "data"); buf.putInt(40, n * 2)
    for (i in 0 until n) {
        val x = wave[i].coerceIn(-1f, 1f)
        buf.putShort(44 + i * 2, if (x < 0)
            (x * 0x8000).toInt().toShort() else (x * 0x7FFF).toInt().toShort())
    }
    out.writeBytes(buf.array())
}
