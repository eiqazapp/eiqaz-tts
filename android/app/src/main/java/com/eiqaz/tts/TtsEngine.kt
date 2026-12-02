package com.eiqaz.tts

/*
 * TtsEngine.kt — محرك التوليد الكامل داخل تطبيق الأندرويد
 * ===========================================================================
 * يشغّل النماذج الثلاثة محليًا على الهاتف عبر ONNX Runtime (XNNPACK/CPU):
 *   catt_eo.onnx (تشكيل) + mixertts_*.onnx (نص→mel) + vocos22.onnx (mel→موجة)
 *
 * نفس مسار تجربة المتصفح المُختبر (web-exp/app.js) حرفيًا:
 *   نص خام → prepareTextRich (تطبيع + تشكيل اختياري) → توكنز
 *   → mixertts (text, pace, speaker) → mel → vocos (mel_spec, denoise)
 *   → موجة 22050Hz.
 *
 * التحكم بالمعاملات داخل النموذج نفسه:
 *   - pace   (مدخل سكالر بالنموذج الصوتي: 0.5–1.5)
 *   - speaker(مدخل سكالر بالنموذج الصوتي: 0 ذكر مصري / 1 أنثى مصرية / 2-6 MSA)
 *   - denoise(مدخل بالمُصوِّت: 0.000–0.050)
 *   - dialect/diacritize (سياسة خط النص: تلقائي/مصري/فصحى، تشكيل تلقائي/يدوي)
 */

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.Closeable
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.io.File

class TtsException(message: String) : Exception(message)

/** باراميترات التوليد — كلها تمر داخل النماذج أو خط النص */
data class SynthParams(
    val speaker: Int = 0,          // 0 ذكر مصري، 1 أنثى مصرية، 2-6 MSA
    val pace: Float = 1.0f,       // سرعة الكلام (مدخل النموذج الصوتي)
    val denoise: Float = 0.005f,  // شدة التنقية (مدخل المُصوِّت)
    val dialect: String = "auto", // auto | egy | msa
    val diacritize: String = "auto", // auto | egyptian | fusha | manual
)

/** نتيجة توليد مقطع واحد */
class ChunkResult(
    val text: String,
    val dialect: String,
    val prepared: String,
    val nTokens: Int,
    val wave: FloatArray,
    val melMs: Long,
    val vocMs: Long,
) {
    val audioS: Double get() = wave.size / 22050.0
}

/** معلومات نموذج صوتي متاح في assets */
class AcousticVariant(val file: String, val id: String, val sizeBytes: Long)

class TtsEngine(
    val acousticFile: String,
    vocosFile: String,
    cattFile: String?,
    val pipeline: TextPipeline,
    private val assetsRoot: String,           // مجلد الملفات المنسوخة (filesDir/models)
    numThreads: Int = 0,
) : Closeable {

    companion object {
        const val SAMPLE_RATE = 22050
        /** أسماء ملفات النماذج الصوتية بالأولوية الافتراضية (مثل تفضيل المتصفح) */
        private val ACOUSTIC_IDS = linkedMapOf(
            "mixertts_fp16.onnx" to "fp16",
            "mixertts_fp32.onnx" to "fp32",
            "mixertts_int8dyn.onnx" to "int8dyn",
            "mixertts_int8static.onnx" to "int8static")

        fun acousticId(file: String): String? =
            ACOUSTIC_IDS[file] ?: file.removePrefix("mixertts_").removeSuffix(".onnx")

        /** أفضل نسخة افتراضية: fp16 ثم fp32 ثم البقية */
        fun defaultAcoustic(files: List<String>): String? =
            ACOUSTIC_IDS.keys.firstOrNull { files.contains(it) }
                ?: files.firstOrNull { it.endsWith(".onnx") }

        /**
         * إنشاء جلسات بخيارات موحدة: XNNPACK أولاً (أسرع على أندرويد)،
         * وإن فشل تهيئتها نرجع إلى CPU خالص — لا نوقف التطبيق.
         */
        private fun openSession(env: OrtEnvironment, path: String, threads: Int): OrtSession {
            val attempts = listOf<() -> OrtSession.SessionOptions>({
                OrtSession.SessionOptions().apply {
                    if (threads > 0) setIntraOpNumThreads(threads)
                    addXnnpack(mapOf("intra_op_num_threads" to maxOf(1, threads).toString()))
                }
            }, {
                OrtSession.SessionOptions().apply {
                    if (threads > 0) setIntraOpNumThreads(threads)
                    addCPU(true)
                }
            })
            var lastErr: Exception? = null
            for (mk in attempts) {
                try {
                    mk().use { o -> return env.createSession(path, o) }
                } catch (e: Exception) {
                    lastErr = e
                }
            }
            throw TtsException("فشل تحميل النموذج $path: ${lastErr?.message}")
        }
    }

    private val env = OrtEnvironment.getEnvironment()
    private val threads = if (numThreads > 0) numThreads
    else (Runtime.getRuntime().availableProcessors() - 1).coerceIn(2, 4)

    val catt = CattTashkeel()
    private val mixSession: OrtSession
    private val vocSession: OrtSession
    private val cattSession: OrtSession?
    private val cattRunner: CattRunner?

    /** أزمنة تحميل الجلسات للعرض في التشخيص */
    val loadMs: Map<String, Long>

    init {
        val t0 = System.nanoTime()
        mixSession = openSession(env, File(assetsRoot, acousticFile).toString(), threads)
        val t1 = System.nanoTime()
        vocSession = openSession(env, File(assetsRoot, vocosFile).toString(), threads)
        val t2 = System.nanoTime()
        if (cattFile != null) {
            cattSession = openSession(env, File(assetsRoot, cattFile).toString(), threads)
            cattRunner = object : CattRunner {
                override fun run(inputIds: LongArray): CattLogits {
                    val tensor = OnnxTensor.createTensor(
                        env, LongBuffer.wrap(inputIds),
                        longArrayOf(1, inputIds.size.toLong()))
                    tensor.use {
                        cattSession!!.run(mapOf("in_token_ids" to it)).use { res ->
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
        } else {
            cattSession = null
            cattRunner = null
        }
        val t3 = System.nanoTime()
        loadMs = mapOf(
            "mixer" to (t1 - t0) / 1_000_000,
            "vocoder" to (t2 - t1) / 1_000_000,
            "catt" to (t3 - t2) / 1_000_000)
    }

    val hasCatt: Boolean get() = cattRunner != null
    val acousticId: String get() = acousticId(acousticFile) ?: acousticFile

    /** تقسيم النص مع اللهجات (وضع auto: لكل جملة لهجتها) */
    fun planChunks(raw: String, params: SynthParams): List<Pair<String, String>> {
        val clean = raw.trim()
        if (clean.isEmpty()) return emptyList()
        return if (params.dialect == "auto") {
            pipeline.splitIntoChunksAuto(clean, pipeline.TRAIN_MAX_TOKENS)
        } else {
            pipeline.splitIntoChunks(clean, params.dialect, pipeline.TRAIN_MAX_TOKENS)
                .map { it to params.dialect }
        }
    }

    /**
     * توليد مقطع واحد (مطابق synthChunk في web-exp/app.js):
     * يرمي TtsException برسالة عربية عند أي خلل، ويرجع null إذا أُلغي الطلب.
     */
    fun synthChunk(
        rawText: String,
        params: SynthParams,
        dialectOverride: String? = null,
        isCancelled: (() -> Boolean)? = null,
    ): ChunkResult? {
        val dialectFor = dialectOverride ?: params.dialect
        val cattFn: ((String) -> String)? = if (hasCatt) {
            { t -> catt.predict(cattRunner!!, t) }
        } else null
        val res = try {
            pipeline.prepareTextRich(rawText, params.diacritize, dialectFor, cattFn)
        } catch (e: IllegalArgumentException) {
            throw TtsException(e.message ?: "خطأ في تجهيز النص")
        }
        val dialectUsed = res.dialectResolved
        val toks = if (dialectUsed == "msa") pipeline.toksMs(res.text)
        else pipeline.toksEgy(res.text)
        val ids = try {
            pipeline.tokensToIds(toks)
        } catch (e: IllegalArgumentException) {
            throw TtsException(e.message ?: "رمز غير معروف")
        }
        if (ids.size < 2) throw TtsException("مقطع قصير جدًا بعد الترميز")
        if (isCancelled?.invoke() == true) return null

        // النموذج الصوتي — نفس الأشكال المثبتة في اختبار JVM:
        // text int64[1,N] · pace float32 [] · speaker int64 [] → mel float32[1,80,T]
        val tMel = System.nanoTime()
        val melRes = OnnxTensor.createTensor(
            env, LongBuffer.wrap(ids.map { it.toLong() }.toLongArray()),
            longArrayOf(1, ids.size.toLong())).use { textT ->
            OnnxTensor.createTensor(
                env, FloatBuffer.wrap(floatArrayOf(params.pace)), longArrayOf()).use { paceT ->
                OnnxTensor.createTensor(
                    env, LongBuffer.wrap(longArrayOf(params.speaker.toLong())),
                    longArrayOf()).use { spkT ->
                    mixSession.run(mapOf(
                        "text" to textT, "pace" to paceT, "speaker" to spkT))
                }
            }
        }
        if (isCancelled?.invoke() == true) { melRes.close(); return null }
        val melMs = (System.nanoTime() - tMel) / 1_000_000
        val mel = melRes.get("mel").get() as OnnxTensor

        // المُصوِّت — mel_spec + denoise float32[1] → wave float32[1,T']
        val tWav = System.nanoTime()
        val wavRes = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(floatArrayOf(params.denoise)), longArrayOf(1)).use { denT ->
            vocSession.run(mapOf("mel_spec" to mel, "denoise" to denT))
        }
        val vocMs = (System.nanoTime() - tWav) / 1_000_000
        val wavTensor = wavRes.iterator().next().value as OnnxTensor
        val shape = wavTensor.info.shape
        val total = shape.fold(1L) { a, b -> a * b }.toInt()
        val fb = wavTensor.floatBuffer
        val wave = FloatArray(total)
        fb.get(wave)
        wavRes.close()
        melRes.close()
        if (isCancelled?.invoke() == true) return null
        return ChunkResult(rawText, dialectUsed, res.text, ids.size, wave, melMs, vocMs)
    }

    override fun close() {
        mixSession.close()
        vocSession.close()
        cattSession?.close()
    }
}

// ============================================================================
// معالجة الموجات — نفس سياسات web-exp/app.js (تلاشي الحواف + توحيد النبرة)
// ============================================================================
object WaveOps {
    const val SAMPLE_RATE = 22050
    const val CHUNK_GAP_S = 0.22
    const val EDGE_FADE_S = 0.008

    fun edgeFade(w: FloatArray): FloatArray {
        val fade = maxOf(1, (EDGE_FADE_S * SAMPLE_RATE).toInt())
        if (w.size > 2 * fade) {
            for (i in 0 until fade) {
                val g = i.toFloat() / fade
                w[i] *= g
                w[w.size - 1 - i] *= g
            }
        }
        return w
    }

    fun rms(w: FloatArray): Double {
        var s = 0.0
        for (v in w) s += (v * v).toDouble()
        return kotlin.math.sqrt(s / maxOf(1, w.size))
    }

    /** توحيد نبرة سببي (وضع البث): نحو وسيط المقاطع السابقة — حدود 0.4–2.5 */
    class CausalRmsUnifier {
        private val history = mutableListOf<Double>()
        fun process(wave: FloatArray): FloatArray {
            val w = wave.copyOf()
            edgeFade(w)
            val r = rms(w)
            if (history.isNotEmpty() && r > 1e-6) {
                val sorted = history.sorted()
                val target = sorted[sorted.size / 2]
                if (target > 1e-6) {
                    val g = (target / r).coerceIn(0.4, 2.5)
                    for (i in w.indices) w[i] *= g.toFloat()
                }
            }
            history.add(r)
            return w
        }
        fun reset() = history.clear()
    }

    /** توحيد غير سببي (وضع التوليد الكامل) + فاصل 220ms + تطبيع ذروة 0.9 */
    fun unifyChunksTone(waves: List<FloatArray>): FloatArray? {
        if (waves.isEmpty()) return null
        val arrs = waves.map { it.copyOf() }
        val rmsList = arrs.map { rms(it) }
        if (arrs.size > 1) {
            val target = rmsList.sorted()[rmsList.size / 2]
            if (target > 1e-6) {
                for (i in arrs.indices) {
                    if (rmsList[i] > 1e-6) {
                        val g = (target / rmsList[i]).coerceIn(0.4, 2.5)
                        for (j in arrs[i].indices) arrs[i][j] *= g.toFloat()
                    }
                }
            }
        }
        for (w in arrs) edgeFade(w)
        val gap = FloatArray((CHUNK_GAP_S * SAMPLE_RATE).toInt())
        var out = arrs[0]
        for (i in 1 until arrs.size) {
            val joined = FloatArray(out.size + gap.size + arrs[i].size)
            System.arraycopy(out, 0, joined, 0, out.size)
            System.arraycopy(gap, 0, joined, out.size, gap.size)
            System.arraycopy(arrs[i], 0, joined, out.size + gap.size, arrs[i].size)
            out = joined
        }
        var peak = 0f
        for (v in out) peak = maxOf(peak, kotlin.math.abs(v))
        if (peak > 1e-6) {
            val g = 0.9f / peak
            for (i in out.indices) out[i] *= g
        }
        return out
    }

    /** كتابة WAV 16bit أحادي 22050Hz */
    fun writeWav(wave: FloatArray, out: File) {
        val n = wave.size
        val buf = ByteBuffer.allocate(44 + n * 2)
        buf.order(ByteOrder.LITTLE_ENDIAN)
        fun s(o: Int, v: String) {
            for (i in v.indices) buf.put(o + i, v[i].code.toByte())
        }
        s(0, "RIFF"); buf.putInt(4, 36 + n * 2); s(8, "WAVE")
        s(12, "fmt "); buf.putInt(16, 16); buf.putShort(20, 1)
        buf.putShort(22, 1); buf.putInt(24, SAMPLE_RATE)
        buf.putInt(28, SAMPLE_RATE * 2); buf.putShort(32, 2); buf.putShort(34, 16)
        s(36, "data"); buf.putInt(40, n * 2)
        for (i in 0 until n) {
            val x = wave[i].coerceIn(-1f, 1f)
            buf.putShort(44 + i * 2,
                if (x < 0) (x * 0x8000).toInt().toShort()
                else (x * 0x7FFF).toInt().toShort())
        }
        out.writeBytes(buf.array())
    }
}
