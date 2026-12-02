package com.eiqaz.tts

/*
 * AudioPlayer.kt — مشغل صوت تدريجي (AudioTrack 22050Hz PCM16)
 * ===========================================================================
 * طابور تشغيل على خيط مستقل: كل موجة تُكتب إلى AudioTrack فور جاهزيتها مع
 * تلاشي حواف 8ms، وبفاصل 220ms بين المقاطع (نفس سياسة تجربة المتصفح).
 * المقاطعة فورية حقيقية (epoch): زيادة العدّاد تُسقط كل الطابور وتوقف
 * الكتابة في نفس اللحظة — ولا انتظار لمقطع جارٍ.
 */

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.atomic.AtomicLong

class AudioPlayer {

    companion object {
        const val SAMPLE_RATE = 22050
        private val QUEUE_END = FloatArray(0)   // أمر إنهاء الخيط
    }

    private data class Item(val epoch: Long, val wave: FloatArray, val gapAfter: Boolean)

    private val queue = LinkedBlockingQueue<Item>()
    private val currentEpoch = AtomicLong(0)
    private var thread: Thread? = null
    private var track: AudioTrack? = null
    @Volatile private var trackPaused = false

    /** الجلسة الحالية — كل جدولة تحمل نفس الرقم وكل مقاطعة تزيده */
    val epoch: Long get() = currentEpoch.get()

    /** بدء جلسة تشغيل جديدة (يُسقط أي طابور سابق) */
    fun beginSession(): Long {
        currentEpoch.incrementAndGet()
        queue.clear()
        ensureThread()
        return currentEpoch.get()
    }

    /** جدولة موجة للطابور (تُشغّل بعد ما قبلها) */
    fun schedule(epoch: Long, wave: FloatArray, gapAfter: Boolean = true) {
        if (epoch != currentEpoch.get()) return   // طلب قديم — إسقاط
        queue.put(Item(epoch, wave, gapAfter))
    }

    /** إيقاف فوري: إسقاط الطابور + كتم الكتابة الجارية في نفس اللحظة */
    fun stopAll(): Long {
        val e = currentEpoch.incrementAndGet()
        queue.clear()
        try {
            track?.let {
                it.pause()
                it.flush()
            }
            trackPaused = true
        } catch (_: Exception) {
        }
        return e
    }

    /** إعادة التشغيل بعد إيقاف: نفس الجلسة تستمر */
    fun resume() {
        trackPaused = false
        try {
            track?.play()
        } catch (_: Exception) {
        }
    }

    val isStopped: Boolean get() = trackPaused

    private fun ensureThread() {
        if (thread?.isAlive == true) return
        val t = Thread({ playbackLoop() }, "eiqaz-audio")
        t.isDaemon = true
        t.priority = Thread.MAX_PRIORITY - 1
        t.start()
        thread = t
    }

    private fun obtainTrack(): AudioTrack {
        track?.let { return it }
        val minBuf = AudioTrack.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val bufSize = maxOf(minBuf * 2, SAMPLE_RATE * 2)   // ≥ نصف ثانية
        val t = AudioTrack(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build(),
            AudioFormat.Builder()
                .setSampleRate(SAMPLE_RATE)
                .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                .build(),
            bufSize, AudioTrack.MODE_STREAM, AudioManager.AUDIO_SESSION_ID_GENERATE)
        t.play()
        track = t
        trackPaused = false
        return t
    }

    private fun playbackLoop() {
        while (true) {
            val item = try {
                queue.take()
            } catch (_: InterruptedException) {
                continue
            }
            if (item.wave.isEmpty()) return   // أمر إنهاء
            if (item.epoch != currentEpoch.get()) continue   // إسقاط المقاطع الملغاة
            try {
                val tr = obtainTrack()
                if (trackPaused) resume()
                writePcm(tr, item)
                if (item.gapAfter && item.epoch == currentEpoch.get()) {
                    val gap = ShortArray(
                        (WaveOps.CHUNK_GAP_S * SAMPLE_RATE).toInt())
                    writeShorts(tr, gap)
                }
            } catch (e: Exception) {
                // تعطل المسار (سماعة/بلوتوث) — نحاول مسارًا جديدًا في المرة القادمة
                try { track?.release() } catch (_: Exception) {}
                track = null
            }
        }
    }

    private fun writePcm(tr: AudioTrack, item: Item) {
        val n = item.wave.size
        val chunk = SAMPLE_RATE / 4   // كتابة ربع ثانية كل مرة (استجابة مقاطعة أسرع)
        var i = 0
        while (i < n) {
            if (item.epoch != currentEpoch.get()) return   // مقاطعة فورية
            val len = minOf(chunk, n - i)
            val buf = ShortArray(len)
            for (k in 0 until len) {
                val x = item.wave[i + k].coerceIn(-1f, 1f)
                buf[k] = if (x < 0) (x * 0x8000).toInt().toShort()
                else (x * 0x7FFF).toInt().toShort()
            }
            writeShorts(tr, buf)
            i += len
        }
    }

    private fun writeShorts(tr: AudioTrack, buf: ShortArray) {
        var off = 0
        while (off < buf.size) {
            val w = tr.write(buf, off, buf.size - off)
            if (w <= 0) return
            off += w
        }
    }

    fun release() {
        currentEpoch.incrementAndGet()
        queue.clear()
        try { queue.put(Item(-1, QUEUE_END, false)) } catch (_: Exception) {}
        try {
            thread?.join(500)
        } catch (_: InterruptedException) {
        }
        try { track?.release() } catch (_: Exception) {}
        track = null
        thread = null
    }
}
