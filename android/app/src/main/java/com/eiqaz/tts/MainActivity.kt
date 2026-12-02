package com.eiqaz.tts

/*
 * MainActivity.kt — واجهة تطبيق إيقاز للأندرويد (عربية RTL)
 * ===========================================================================
 * تشغيل كامل داخل الهاتف: النماذج الثلاثة عبر ONNX Runtime + خط النص
 * المنقول إلى Kotlin (المثبت تكافؤه 118/118 على JVM بنفس fixtures
 * المتصفح). كل المعاملات داخل النموذج متاحة:
 *   speaker (متحدث) · pace (سرعة) · denoise (تنقية) · dialect (لهجة) ·
 *   diacritize (تشكيل) — بالواجهة مباشرة.
 *
 * وضعان للتوليد (مطابقا تجربة المتصفح):
 *   «توليد كامل»  — كل المقاطع ثم توحيد نبرة غير سببي ثم تشغيل واحد.
 *   «بث تدريجي»  — كل مقطع يُشغَّل فور جاهزيته (توحيد سببي) مع مقاطعة فورية.
 */

import android.annotation.SuppressLint
import android.app.Activity
import android.content.ContentValues
import android.content.pm.PackageManager
import android.graphics.Typeface
import android.media.AudioManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.text.Editable
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : Activity() {

    private lateinit var statusView: TextView
    private lateinit var modelSpinner: Spinner
    private lateinit var speakerSpinner: Spinner
    private lateinit var dialectSpinner: Spinner
    private lateinit var diacritizeSpinner: Spinner
    private lateinit var paceSeek: SeekBar
    private lateinit var paceVal: TextView
    private lateinit var denoiseSeek: SeekBar
    private lateinit var denoiseVal: TextView
    private lateinit var textInput: EditText
    private lateinit var metricsView: TextView
    private lateinit var chunkList: LinearLayout
    private lateinit var btnFull: Button
    private lateinit var btnStream: Button
    private lateinit var btnInterrupt: Button
    private lateinit var btnSave: Button
    private lateinit var mainProgress: ProgressBar

    private val main = Handler(Looper.getMainLooper())
    private val busy = AtomicBoolean(false)
    private var cancelled = AtomicBoolean(false)

    private var engine: TtsEngine? = null
    private var pipeline: TextPipeline? = null
    private val player = AudioPlayer()
    private var lastFullWave: FloatArray? = null
    private var variants: MutableList<AcousticVariant> = mutableListOf()

    private val prefs by lazy { getSharedPreferences("eiqaz", MODE_PRIVATE) }

    /** المتحدثون المدربون — نفس خريطة infer.py */
    private val speakers = listOf(
        0 to "ذكر مصري (Speaker 01)",
        1 to "أنثى مصرية (Speaker 02)",
        2 to "فصحى — ذكر كلاسيكي",
        3 to "فصحى — أنثى",
        4 to "فصحى", 5 to "فصحى", 6 to "فصحى")

    @SuppressLint("SetTextI18n")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        bindViews()
        setupControls()
        wireButtons()
        ensureModelsReady()
    }

    private fun bindViews() {
        statusView = findViewById(R.id.statusView)
        modelSpinner = findViewById(R.id.modelSpinner)
        speakerSpinner = findViewById(R.id.speakerSpinner)
        dialectSpinner = findViewById(R.id.dialectSpinner)
        diacritizeSpinner = findViewById(R.id.diacritizeSpinner)
        paceSeek = findViewById(R.id.paceSeek)
        paceVal = findViewById(R.id.paceVal)
        denoiseSeek = findViewById(R.id.denoiseSeek)
        denoiseVal = findViewById(R.id.denoiseVal)
        textInput = findViewById(R.id.textInput)
        metricsView = findViewById(R.id.metricsView)
        chunkList = findViewById(R.id.chunkList)
        btnFull = findViewById(R.id.btnFull)
        btnStream = findViewById(R.id.btnStream)
        btnInterrupt = findViewById(R.id.btnInterrupt)
        btnSave = findViewById(R.id.btnSave)
        mainProgress = findViewById(R.id.mainProgress)

        textInput.setText(prefs.getString("text", PRESETS["short"]))
        textInput.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
            override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
            override fun afterTextChanged(s: Editable?) {
                prefs.edit().putString("text", s?.toString() ?: "").apply()
            }
        })
    }

    @SuppressLint("SetTextI18n")
    private fun setupControls() {
        // اللهجة والتشكيل — تفضيلات محفوظة
        fun fill(sp: Spinner, items: Array<String>, saved: String?) {
            val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, items)
            adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
            sp.adapter = adapter
            saved?.let { s -> items.indexOfFirst { it == s } }
                ?.takeIf { it >= 0 }?.let { sp.setSelection(it) }
        }
        val dialects = arrayOf("تلقائي (كشف لكل جملة)", "مصري", "فصحى")
        val dialectKeys = arrayOf("auto", "egy", "msa")
        fill(dialectSpinner, dialects, prefs.getString("dialect", null))
        val diacritizeModes = arrayOf(
            "تشكيل تلقائي (حسب كثافة النص)", "تشكيل مصري (catt + سياسة القاف)",
            "تشكيل فصحى (catt)", "يدوي (النص كما هو)")
        val diacKeys = arrayOf("auto", "egyptian", "fusha", "manual")
        fill(diacritizeSpinner, diacritizeModes, prefs.getString("diacritize", null))
        val speakerNames = speakers.map { it.second }.toTypedArray()
        fill(speakerSpinner, speakerNames, prefs.getString("speaker", null))

        dialectSpinner.onItemSelectedListener = persisting("dialect", dialectKeys)
        diacritizeSpinner.onItemSelectedListener = persisting("diacritize", diacKeys)
        speakerSpinner.onItemSelectedListener = persisting("speaker",
            speakers.map { it.first.toString() }.toTypedArray())

        // السرعة: شريط 50–150 (%) → 0.50–1.50 — مدخل النموذج مباشرة
        paceSeek.progress = prefs.getInt("pace", 100)
        paceVal.text = String.format(Locale.US, "%.2f×", paceSeek.progress / 100f)
        paceSeek.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                paceVal.text = String.format(Locale.US, "%.2f×", p / 100f)
                prefs.edit().putInt("pace", p).apply()
            }
            override fun onStartTrackingTouch(sb: SeekBar?) {}
            override fun onStopTrackingTouch(sb: SeekBar?) {}
        })
        // التنقية: شريط 0–50 → 0.000–0.050 — مدخل المُصوِّت مباشرة
        denoiseSeek.progress = prefs.getInt("denoise", 5)
        denoiseVal.text = String.format(Locale.US, "%.3f", denoiseSeek.progress / 1000f)
        denoiseSeek.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                denoiseVal.text = String.format(Locale.US, "%.3f", p / 1000f)
                prefs.edit().putInt("denoise", p).apply()
            }
            override fun onStartTrackingTouch(sb: SeekBar?) {}
            override fun onStopTrackingTouch(sb: SeekBar?) {}
        })
    }

    private fun persisting(key: String, keys: Array<String>) =
        object : AdapterView.OnItemSelectedListener {
            override fun onNothingSelected(p: AdapterView<*>?) {}
            override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                if (pos in keys.indices) {
                    prefs.edit().putString(key, keys[pos]).apply()
                }
            }
        }

    private fun currentParams(): SynthParams {
        val spkKey = prefs.getString("speaker", "0")!!.toInt()
        return SynthParams(
            speaker = spkKey,
            pace = paceSeek.progress / 100f,
            denoise = denoiseSeek.progress / 1000f,
            dialect = when (dialectSpinner.selectedItemPosition) {
                1 -> "egy"; 2 -> "msa"; else -> "auto"
            },
            diacritize = when (diacritizeSpinner.selectedItemPosition) {
                1 -> "egyptian"; 2 -> "fusha"; 3 -> "manual"; else -> "auto"
            },
        )
    }

    private fun wireButtons() {
        btnFull.setOnClickListener { runGeneration(stream = false) }
        btnStream.setOnClickListener { runGeneration(stream = true) }
        btnInterrupt.setOnClickListener { interrupt() }
        btnSave.setOnClickListener { saveLastWav() }
        findViewById<View>(R.id.presetShort).setOnClickListener { textInput.setText(PRESETS["short"]) }
        findViewById<View>(R.id.presetLong).setOnClickListener { textInput.setText(PRESETS["long"]) }
        findViewById<View>(R.id.presetQaf).setOnClickListener { textInput.setText(PRESETS["qaf"]) }
        findViewById<View>(R.id.presetMsa).setOnClickListener { textInput.setText(PRESETS["msa"]) }
    }

    private fun setStatus(msg: String) = main.post { statusView.text = msg }

    // ========================================================================
    // تهيئة النماذج: نسخ assets → ملفات ثم إنشاء الجلسات
    // ========================================================================
    private fun ensureModelsReady() {
        mainProgress.visibility = View.VISIBLE
        setStatus("تهيئة النماذج أول مرة… (نسخ إلى مساحة التطبيق)")
        Thread({
            try {
                val t0 = System.currentTimeMillis()
                val root = File(filesDir, "models")
                if (!root.exists()) root.mkdirs()
                val assetsList = assets.list("models")?.toList() ?: emptyList()
                if (assetsList.none { it.endsWith(".onnx") }) {
                    main.post { mainProgress.visibility = View.GONE }
                    setStatus("لا توجد نماذج في assets/models — شغّل "
                        + "android/prepare_models.sh (أو .bat) بعد بناء النماذج أولًا.")
                    return@Thread
                }
                // إعادة النسخ عند تحديث الـAPK (نماذج جديدة داخل الحزمة)
                // أو عند نقص أي ملف — بلا فحص حجم غير موثوق للأصول المضغوطة
                val pkg = packageManager.getPackageInfo(packageName, 0)
                val stamp = "${pkg.versionCode}:${pkg.lastUpdateTime}"
                val needInstall = prefs.getString("models_stamp", null) != stamp
                    || assetsList.any { !File(root, it).exists() }
                if (needInstall) {
                    for (a in assetsList) {
                        setStatus("نسخ $a …")
                        assets.open("models/$a").use { ins ->
                            File(root, "$a.tmp").outputStream().use { os ->
                                ins.copyTo(os, 1 shl 16)
                            }
                        }
                        File(root, "$a.tmp").renameTo(File(root, a))
                    }
                    prefs.edit().putString("models_stamp", stamp).apply()
                }
                val data = assets.open("models/textpipe_data.json")
                    .use { it.readBytes().toString(Charsets.UTF_8) }
                pipeline = TextPipeline(TextPipeData.fromJsonText(data))

                variants = assetsList.filter { it.endsWith(".onnx") && it.startsWith("mixertts") }
                    .map { AcousticVariant(it, TtsEngine.acousticId(it) ?: it, File(root, it).length()) }
                    .sortedBy { PREF_ORDER.indexOf(it.file) }
                    .toMutableList()
                if (variants.isEmpty()) {
                    main.post { mainProgress.visibility = View.GONE }
                    setStatus("لا يوجد نموذج صوتي (mixertts_*.onnx) في assets/models.")
                    return@Thread
                }
                main.post { fillModelSpinner(root) }
                val eng = buildEngine(root, TtsEngine.defaultAcoustic(
                    variants.map { it.file })!!)
                engine = eng
                setStatus("النموذج جاهز (${eng.acousticId}) — "
                    + "تحميل ${System.currentTimeMillis() - t0}مللي، "
                    + "النوى ${Runtime.getRuntime().availableProcessors()}")
            } catch (e: Exception) {
                main.post { mainProgress.visibility = View.GONE }
                setStatus("خطأ في تهيئة النماذج: ${e.message}")
            } finally {
                main.post { mainProgress.visibility = View.GONE }
            }
        }, "eiqaz-init").start()
    }

    private val PREF_ORDER = listOf(
        "mixertts_fp16.onnx", "mixertts_fp32.onnx",
        "mixertts_int8dyn.onnx", "mixertts_int8static.onnx")

    private fun fillModelSpinner(root: File) {
        val labels = variants.map { v ->
            val label = when (v.id) {
                "fp16" -> "FP16 (توازن السرعة/الحجم)"
                "fp32" -> "FP32 (المرجع الكامل)"
                "int8dyn" -> "INT8 ديناميكي (الأصغر)"
                else -> "INT8 ثابت (معاير)"
            }
            "${label} — ${"%.1f".format(v.sizeBytes / 1e6)}MB"
        }
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, labels)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        // ربط المستمع بعد setSelection حتى لا يطلق حدث البداية بناء محرك مكرر
        modelSpinner.onItemSelectedListener = null
        modelSpinner.adapter = adapter
        modelSpinner.setSelection(0)
        modelSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onNothingSelected(p: AdapterView<*>?) {}
            override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                if (pos !in variants.indices) return
                val chosen = variants[pos].file
                if (engine?.acousticFile == chosen) return
                Thread({
                    try {
                        setStatus("تبديل النموذج إلى ${variants[pos].id}…")
                        val old = engine
                        engine = buildEngine(File(filesDir, "models"), chosen)
                        old?.close()
                        setStatus("النموذج جاهز (${engine!!.acousticId})")
                    } catch (e: Exception) {
                        setStatus("فشل التبديل: ${e.message}")
                    }
                }, "eiqaz-switch").start()
            }
        }
    }

    private fun buildEngine(root: File, acousticFile: String): TtsEngine {
        val pipe = pipeline ?: throw TtsException("خط النص غير مهيأ")
        val cattFile = if (File(root, "catt_eo.onnx").exists()) "catt_eo.onnx" else null
        // المُصوِّت: نفضّل نسخة fp16 (نصف الحجم — تكافؤ PASS في القياس)
        // إن وُجدت، وإلا النسخة الأصلية as-is
        val vocosFile = when {
            File(root, "vocos22_fp16.onnx").exists() -> "vocos22_fp16.onnx"
            File(root, "vocos22.onnx").exists() -> "vocos22.onnx"
            else -> throw TtsException("vocos22.onnx غير موجود في assets/models")
        }
        if (cattFile == null && currentParams().diacritize in listOf("auto", "egyptian", "fusha")) {
            setStatus("تنبيه: catt_eo.onnx غير مضمّن — التشكيل التلقائي غير متاح "
                + "(استخدم وضع «يدوي» أو أضف الملف)")
        }
        return TtsEngine(
            acousticFile = acousticFile,
            vocosFile = vocosFile,
            cattFile = cattFile,
            pipeline = pipe,
            assetsRoot = root.toString(),
        )
    }

    // ========================================================================
    // التوليد — كامل أو تدريجي
    // ========================================================================
    private fun runGeneration(stream: Boolean) {
        if (busy.getAndSet(true)) return
        val eng = engine
        val pipe = pipeline
        if (eng == null || pipe == null) {
            busy.set(false)
            Toast.makeText(this, "النماذج غير جاهزة بعد…", Toast.LENGTH_SHORT).show()
            return
        }
        val raw = textInput.text?.toString()?.trim() ?: ""
        if (raw.isEmpty()) {
            busy.set(false)
            Toast.makeText(this, "اكتب نصًا أولًا", Toast.LENGTH_SHORT).show()
            return
        }
        btnFull.isEnabled = false
        btnStream.isEnabled = false
        btnInterrupt.isEnabled = true
        btnSave.isEnabled = false
        chunkList.removeAllViews()
        metricsView.text = ""
        cancelled.set(false)
        lastFullWave = null

        val params = currentParams()
        Thread({
            try {
                val playEpoch = player.beginSession()
                val chunks = eng.planChunks(raw, params)
                if (chunks.isEmpty()) throw TtsException("النص لا يحتوي حروفًا عربية")

                val tGen0 = System.nanoTime()
                val waves = mutableListOf<FloatArray>()
                val unifier = WaveOps.CausalRmsUnifier()
                var nTokens = 0
                var melMsAll = 0L
                var vocMsAll = 0L
                var audioS = 0.0
                var firstAudioMs: Long? = null

                for (i in chunks.indices) {
                    if (cancelled.get()) throw Cancelled()
                    val (chunkText, dialect) = chunks[i]
                    setStatus(if (stream) "بث تدريجي: مقطع ${i + 1}/${chunks.size}…"
                    else "توليد المقطع ${i + 1}/${chunks.size}…")
                    val chunkStart = System.nanoTime()
                    val c = eng.synthChunk(chunkText, params, dialect) { cancelled.get() }
                        ?: throw Cancelled()
                    nTokens += c.nTokens
                    melMsAll += c.melMs
                    vocMsAll += c.vocMs
                    audioS += c.audioS
                    if (stream) {
                        val w = unifier.process(c.wave)
                        player.schedule(playEpoch, w)
                        if (firstAudioMs == null) {
                            firstAudioMs = (System.nanoTime() - chunkStart) / 1_000_000
                        }
                        addChunkRow(i + 1, chunkText, c, "قيد التشغيل")
                    } else {
                        waves.add(c.wave)
                        addChunkRow(i + 1, chunkText, c, "جاهز")
                    }
                }
                val genS = (System.nanoTime() - tGen0) / 1e9

                var nChunks = chunks.size
                if (!stream) {
                    val final = WaveOps.unifyChunksTone(waves)
                        ?: throw TtsException("لا مخرجات")
                    lastFullWave = final
                    audioS = final.size / 22050.0
                    player.schedule(playEpoch, final, gapAfter = false)
                }

                val rtf = if (audioS > 0) genS / audioS else null
                val m = buildString {
                    if (stream && firstAudioMs != null) {
                        append("TTFA: ").append(String.format(Locale.US, "%.2f", firstAudioMs / 1000.0)).append(" ث")
                    }
                    append("  |  التوليد: ").append(String.format(Locale.US, "%.2f", genS)).append(" ث")
                    append("  |  الصوت: ").append(String.format(Locale.US, "%.1f", audioS)).append(" ث")
                    rtf?.let { append("  |  RTF: ").append(String.format(Locale.US, "%.3f", it)) }
                    append("  |  مقاطع: ").append(nChunks)
                    append("  |  توكنز: ").append(nTokens)
                    append("  |  mel+voc: ").append(melMsAll).append("+").append(vocMsAll).append(" مللي")
                }
                main.post { metricsView.text = m }
                setStatus("تم — $nChunks مقطعًا"
                    + (rtf?.let { " · RTF ${"%.3f".format(it)}" } ?: ""))
            } catch (e: Cancelled) {
                setStatus("أُلغي الطلب — جاهز لطلب جديد.")
                main.post {
                    btnFull.isEnabled = true
                    btnStream.isEnabled = true
                    btnInterrupt.isEnabled = false
                }
            } catch (e: Exception) {
                setStatus("خطأ: ${e.message}")
                main.post {
                    btnFull.isEnabled = true
                    btnStream.isEnabled = true
                    btnInterrupt.isEnabled = false
                }
            } finally {
                main.post {
                    btnFull.isEnabled = true
                    btnStream.isEnabled = true
                    btnInterrupt.isEnabled = false
                    if (lastFullWave != null) btnSave.isEnabled = true
                }
                busy.set(false)
            }
        }, "eiqaz-gen").start()
    }

    private class Cancelled : Exception()

    private fun addChunkRow(idx: Int, chunkText: String, c: ChunkResult, state: String) {
        main.post {
            val row = TextView(this).apply {
                text = "مقطع $idx [$state] ${c.nTokens} توكن · " +
                    String.format(Locale.US, "%.1f", c.audioS) + "ث — " +
                    chunkText.take(48) + (if (chunkText.length > 48) "…" else "")
                textSize = 12f
                setPadding(0, 6, 0, 6)
                gravity = Gravity.START
            }
            chunkList.addView(row, 0)
        }
    }

    // ========================================================================
    // المقاطعة والحفظ
    // ========================================================================
    private fun interrupt() {
        cancelled.set(true)
        player.stopAll()
        setStatus("تمت المقاطعة فورًا — جاهز لطلب جديد.")
    }

    private fun saveLastWav() {
        val wave = lastFullWave ?: run {
            Toast.makeText(this, "لا يوجد صوت مولّد بعد (وضع التوليد الكامل)", Toast.LENGTH_LONG).show()
            return
        }
        Thread({
            try {
                val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                val name = "eiqaz_$stamp.wav"
                val bytes = with(WaveOps) {
                    val tmp = File(cacheDir, name)
                    writeWav(wave, tmp)
                    tmp.readBytes()
                }
                if (Build.VERSION.SDK_INT >= 29) {
                    val cv = ContentValues().apply {
                        put(MediaStore.MediaColumns.DISPLAY_NAME, name)
                        put(MediaStore.MediaColumns.MIME_TYPE, "audio/wav")
                        put(MediaStore.MediaColumns.RELATIVE_PATH, "Music/Eiqaz")
                    }
                    val uri: Uri? = contentResolver.insert(
                        MediaStore.Audio.Media.EXTERNAL_CONTENT_URI, cv)
                    uri?.let {
                        contentResolver.openOutputStream(it)?.use { os -> os.write(bytes) }
                    }
                    main.post { Toast.makeText(this, "حُفظ: Music/Eiqaz/$name", Toast.LENGTH_LONG).show() }
                } else {
                    val dir = File(getExternalFilesDir(Environment.DIRECTORY_MUSIC), "Eiqaz")
                    if (!dir.exists()) dir.mkdirs()
                    File(dir, name).writeBytes(bytes)
                    main.post {
                        Toast.makeText(this, "حُفظ: ${dir.absolutePath}/$name",
                            Toast.LENGTH_LONG).show()
                    }
                }
            } catch (e: Exception) {
                main.post { Toast.makeText(this, "فشل الحفظ: ${e.message}", Toast.LENGTH_LONG).show() }
            }
        }, "eiqaz-save").start()
    }

    override fun onPause() {
        super.onPause()
        // إيقاف الكتابة الصوتية عند مغادرة الواجهة (توفير البطارية)
        if (isFinishing) player.release()
    }

    override fun onDestroy() {
        player.release()
        engine?.close()
        super.onDestroy()
    }

    companion object {
        val PRESETS = mapOf(
            "short" to "خلينا نبدأ. الموضوع بسيط. جرب بنفسك. واسمع الفرق. قبل وبعد.",
            "long" to ("النموذج اللغوي بيبعت النص على دفعات، والمحرك لازم يتكلم فورًا "
                + "من أول دفعة، والصوت لازم يفضل شغال بدون انتظار، والمقاطعة لازم "
                + "توقف كل حاجة في نفس اللحظة، وفي الآخر نقيس كل الأزمنة ونقارن النسخ."),
            "qaf" to "قسّمنا قطعة{ق} قماش على رقم{ج} أطفال وكل واحد قال{ء} شكرًا. القرآن{ق} فيه قصص{ق} كتير.",
            "msa" to "سَنَتَعَلَّمُ الْيَوْمَ مَعْنَى التَّفْكِيرِ الْمَنْطِقِيِّ وَأَهَمِّيَّتِهِ فِي حَيَاتِنَا الْيَوْمِيَّةِ.",
        )
    }
}
