package com.eiqaz.tts

/*
 * TextPipeline.kt — منفذ Kotlin لخط معالجة النص العربي (Eiqaz v1)
 * ===========================================================================
 * نقل حرفي (line-by-line) لمنفذ JavaScript المثبت تكافؤه توكن-بموكن مقابل
 * بايثون (web-exp/textpipe.js)، والذي هو نفسه نقل حرفي للمسار الإنتاجي:
 *   inference/lib/eqz_text.py   (التطبيع: أرقام→كلمات، ترقيم، نقحرة لاتينية)
 *   inference/lib/eqz_tokens.py (سياسة القاف v1: q/v/hamza + EGY_SOUND_MAP)
 *   inference/infer.py          (prepare_text_rich + _final_clean + الترميز)
 *   + نفس التفقيم باكوالتير من tts_arabic (phonetise_buckwalter.py)
 *
 * الصحة مضمونة باختبار تكافؤ توكن-بموكن مقابل نفس النصوص الذهبية
 * (android/tests/runJvmTests.kts يشغّل expected_tokens/normalize/dialect/catt).
 *
 * هذا الملف خالٍ من أي اعتماد أندرويدي — يعمل على JVM خالص — حتى يمكن
 * اختباره على الحاسوب مباشرة بنفس fixtures المتصفح.
 *
 * البيانات (الرموز وقوائم القاف) تُحمَّل من textpipe_data.json (نفس ملف
 * web-exp/models بلا أي تعديل).
 */

import org.json.JSONObject

// ============================================================================
// بيانات خط النص — من textpipe_data.json (مولَّدة من بايثون نفسه)
// ============================================================================
class TextPipeData private constructor(
    val egySoundMap: Map<String, String>,
    val trainMaxTokens: Int,
    val forcedQ: Set<String>,
    val forcedG: Set<String>,
    val qafMarkerMap: Map<String, String>,
    val symbols: List<String>,
    val allowedSpeakers: List<Int>,
    val egyptianSpeakers: List<Int>,
) {
    val phonToId: Map<String, Int> = symbols.withIndex().associate { (i, p) -> p to i }

    companion object {
        fun fromJsonText(jsonText: String): TextPipeData {
            val d = JSONObject(jsonText)
            fun objStrMap(o: JSONObject): Map<String, String> {
                val m = LinkedHashMap<String, String>()
                for (k in o.keys()) m[k] = o.getString(k)
                return m
            }
            fun strSet(k: String): Set<String> {
                val a = d.getJSONArray(k)
                val s = LinkedHashSet<String>(a.length())
                for (i in 0 until a.length()) s.add(a.getString(i))
                return s
            }
            val speakers = d.optJSONArray("ALLOWED_SPEAKERS")
            val egySpeakers = d.optJSONArray("EGYPTIAN_SPEAKERS")
            return TextPipeData(
                egySoundMap = objStrMap(d.getJSONObject("EGY_SOUND_MAP")),
                trainMaxTokens = d.getInt("TRAIN_MAX_TOKENS"),
                forcedQ = strSet("FORCED_Q_SKELETONS"),
                forcedG = strSet("FORCED_G_SKELETONS"),
                qafMarkerMap = objStrMap(d.getJSONObject("QAF_MARKER_MAP")),
                symbols = d.getJSONArray("symbols").let { a ->
                    List(a.length()) { a.getString(it) }
                },
                allowedSpeakers = speakers?.let { a -> List(a.length()) { a.getInt(it) } }
                    ?: (0..6).toList(),
                egyptianSpeakers = egySpeakers?.let { a -> List(a.length()) { a.getInt(it) } }
                    ?: listOf(0, 1),
            )
        }
    }
}

// نتيجة prepareTextRich
class PrepareResult(
    val text: String,
    val didVocalize: Boolean,
    val diacritize: String,
    val normalized: String,
    val markers: Boolean,
    val dialectResolved: String,
)

// نتيجة كشف اللهجة
class DialectResult(
    val dialect: String,
    val egyScore: Int,
    val msaScore: Int,
    val density: Double,
    val reason: String,
    val egyHits: List<String>,
    val msaHits: List<String>,
)

class TextPipeline(val data: TextPipeData) {

    // ========================================================================
    // ثوابت من eqz_tokens.py (مولّدة من بايثون نفسه في textpipe_data.json)
    // ========================================================================
    private val EGY_SOUND_MAP = data.egySoundMap      // {'j':'v','^':'t','*':'d'}
    val TRAIN_MAX_TOKENS = data.trainMaxTokens
    private val FORCED_Q = data.forcedQ
    private val FORCED_G = data.forcedG
    private val QAF_DIAC = setOf('a', 'u', 'i', 'F', 'N', 'K', '~', 'o')
    private val QAF_PUNCT = setOf(
        '.', ',', '?', '!', ';', ':', '"', '\'',
        '،', '؛', '…', '(', ')', '—', '-')
    private val QAF_CLITICS = listOf('w', 'f', 'b', 'l', 'k')
    private val MARKER_MAP = data.qafMarkerMap
    private val QAF_PROGRESSIVE_BAQR = Regex("^[wf]?b(?:yt|y|t)?qr>")

    private val AR_LETTERS = Regex("[\u0621-\u063A\u0641-\u064A]")
    private val TATWEEL = 'ـ'   // \u0640

    // ========================================================================
    // أدوات نصية (مكافئات بايثون/JS)
    // ========================================================================
    internal fun pySplit(text: String): List<String> =
        text.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }

    internal fun pyStripChars(s: String, chars: String): String {
        var a = 0
        var b = s.length
        val cs = chars.toSet()
        while (a < b && cs.contains(s[a])) a++
        while (b > a && cs.contains(s[b - 1])) b--
        return s.substring(a, b)
    }

    // دمج JS «+» على قيم نصية أو قوائم (سلوك Array→String) — انظر processWord
    private fun jsToString(v: Any): String = when (v) {
        is String -> v
        is List<*> -> v.joinToString(",")
        else -> v.toString()
    }
    private fun jsPlus(a: Any, b: Any): String = jsToString(a) + jsToString(b)

    // ========================================================================
    // eqz_text.py — التطبيع الموحد
    // ========================================================================
    private val TAG_BIND_RE =
        Regex("([\u0621-\u063A\u0641-\u064A\u064B-\u0652])\\s+(\\{[^{}]{1,2}\\})")
    private val TAG_ANY_RE = Regex("\\{[^{}]{1,2}\\}")
    private val PREFIX_MARKER_RE =
        Regex("\\{([\u0642\u062C\u0621\u0623\u06AFqhg])\\}([\u0621-\u064A][\u0621-\u064A\u064B-\u0652]*)")
    private val PREFIX_INSERT = mapOf(
        'ق' to 'ق', 'ج' to 'ج', 'گ' to 'ج', 'ء' to 'أ', 'أ' to 'أ',
        'q' to 'ق', 'g' to 'ج', 'h' to 'أ')
    private val EASTERN_DIGITS = mapOf(
        '٠' to '0', '١' to '1', '٢' to '2', '٣' to '3', '٤' to '4',
        '٥' to '5', '٦' to '6', '٧' to '7', '٨' to '8', '٩' to '9')

    fun expandPrefixMarkers(text: String): String =
        PREFIX_MARKER_RE.replace(text) { m ->
            val marker = m.groupValues[1][0]
            val word = m.groupValues[2]
            val insert = PREFIX_INSERT[marker] ?: marker
            if (word.startsWith(insert.toString())) word + "{" + marker + "}"
            else insert.toString() + word + "{" + marker + "}"
        }

    fun bindMarkersToWords(text: String): String {
        // JS: text.replace(TAG_BIND_RE, '$1$2') — إزالة الفراغ قبل الوسم
        return TAG_BIND_RE.replace(text) { it.groupValues[1] + it.groupValues[2] }
    }

    private fun isMarker(tag: String): Boolean {
        val inner = tag.substring(1, tag.length - 1)
        return inner.any { "قءأجگqhg".contains(it) } && inner.length <= 2
    }

    fun splitMarkers(text: String): List<Pair<String, String>> {
        val out = mutableListOf<Pair<String, String>>()
        for (w in text.split(" ")) {
            var m: String? = null
            for (mm in TAG_ANY_RE.findAll(w)) {
                if (isMarker(mm.value)) m = mm.value
            }
            val mm = m
            out.add(if (mm != null) Pair(w.split(mm).joinToString(""), mm) else Pair(w, ""))
        }
        return out
    }

    fun rejoinMarkers(wordsWithTags: List<Pair<String, String>>): String =
        wordsWithTags.joinToString(" ") { (w, t) -> if (t.isNotEmpty()) w + t else w }

    // ---- الأرقام → كلمات ----------------------------------------------------
    private val EGY_UNITS = mapOf(
        1L to "واحد", 2L to "اتنين", 3L to "تلاتة", 4L to "أربعة",
        5L to "خمسة", 6L to "ستة", 7L to "سبعة", 8L to "تمانية", 9L to "تسعة")
    private val EGY_TEENS = mapOf(
        11L to "حداشر", 12L to "اتناشر", 13L to "تلتاشر",
        14L to "اربعتاشر", 15L to "خمستاشر", 16L to "ستاشر", 17L to "سبعتاشر",
        18L to "تمنتاشر", 19L to "تسعتاشر")
    private val EGY_TENS = mapOf(
        2L to "عشرين", 3L to "تلاتين", 4L to "أربعين", 5L to "خمسين",
        6L to "ستين", 7L to "سبعين", 8L to "تمانين", 9L to "تسعين")
    private val EGY_HUNDREDS = mapOf(
        1L to "مية", 2L to "ميتين", 3L to "تلاتمية", 4L to "اربعمية",
        5L to "خمسمية", 6L to "ستمية", 7L to "سبعمية", 8L to "تمانمية", 9L to "تسعمية")
    private val EGY_THOUSAND = mapOf(1L to "ألف", 2L to "ألفين")
    private val EGY_MILLION = mapOf(1L to "مليون", 2L to "مليونين")
    private val EGY_MILLIARD = mapOf(1L to "مليار", 2L to "مليارين")

    private val MSA_UNITS = mapOf(
        1L to "واحد", 2L to "اثنين", 3L to "ثلاثة", 4L to "أربعة",
        5L to "خمسة", 6L to "ستة", 7L to "سبعة", 8L to "ثمانية", 9L to "تسعة")
    private val MSA_TEENS = mapOf(
        11L to "أحد عشر", 12L to "اثنا عشر", 13L to "ثلاثة عشر",
        14L to "أربعة عشر", 15L to "خمسة عشر", 16L to "ستة عشر", 17L to "سبعة عشر",
        18L to "ثمانية عشر", 19L to "تسعة عشر")
    private val MSA_TENS = mapOf(
        2L to "عشرون", 3L to "ثلاثون", 4L to "أربعون", 5L to "خمسون",
        6L to "ستون", 7L to "سبعون", 8L to "ثمانون", 9L to "تسعون")
    private val MSA_HUNDREDS = mapOf(
        1L to "مائة", 2L to "مئتان", 3L to "ثلاثمائة",
        4L to "أربعمائة", 5L to "خمسمائة", 6L to "ستمائة", 7L to "سبعمائة",
        8L to "ثمانمائة", 9L to "تسعمائة")
    private val MSA_THOUSAND = mapOf(1L to "ألف", 2L to "ألفان")
    private val MSA_MILLION = mapOf(1L to "مليون", 2L to "مليونان")
    private val MSA_MILLIARD = mapOf(1L to "مليار", 2L to "ملياران")
    private val MSA_PLURALS = mapOf(
        "th3" to "آلاف", "th5" to "ألف", "mn3" to "ملايين", "mn5" to "مليون",
        "md3" to "مليارات", "md5" to "مليار")
    private val EGY_PLURALS = mapOf(
        "th3" to "آلاف", "th5" to "ألف", "mn3" to "ملايين", "mn5" to "مليون",
        "md3" to "مليارات", "md5" to "مليار")

    private val DIGIT_WORDS_EGY = HashMap<Long, String>().apply {
        put(0L, "صفر"); putAll(EGY_UNITS)
    }
    private val DIGIT_WORDS_MSA = HashMap<Long, String>().apply {
        put(0L, "صفر"); putAll(MSA_UNITS)
    }

    private fun under100(n: Long, egy: Boolean): String {
        if (n == 0L) return ""
        if (n < 10L) return (if (egy) EGY_UNITS else MSA_UNITS).getValue(n)
        if (n in 11..19) return (if (egy) EGY_TEENS else MSA_TEENS).getValue(n)
        if (n == 10L) return "عشرة"
        val tens = n / 10
        val unit = n % 10
        val t = (if (egy) EGY_TENS else MSA_TENS).getValue(tens)
        val u = if (unit != 0L) (if (egy) EGY_UNITS else MSA_UNITS).getValue(unit) else ""
        return if (u.isNotEmpty()) "$u و$t" else t
    }

    private fun under1000(n: Long, egy: Boolean): String {
        val out = mutableListOf<String>()
        val h = n / 100
        val rest = n % 100
        if (h != 0L) out.add((if (egy) EGY_HUNDREDS else MSA_HUNDREDS).getValue(h))
        if (rest != 0L) out.add(under100(rest, egy))
        return out.joinToString(" و")
    }

    private fun bigScale(n: Long, one: String, two: String, pl3: String, pl5: String,
                          egy: Boolean): String {
        if (n == 1L) return one
        if (n == 2L) return two
        if (n in 3..10) return under100(n, egy) + " " + pl3
        return under1000(n, egy) + " " + pl5
    }

    fun numberToArabicWords(n: Long, egy: Boolean = true): String {
        if (n == 0L) return "صفر"
        val thMap = if (egy) EGY_THOUSAND else MSA_THOUSAND
        val mnMap = if (egy) EGY_MILLION else MSA_MILLION
        val mdMap = if (egy) EGY_MILLIARD else MSA_MILLIARD
        val pl = if (egy) EGY_PLURALS else MSA_PLURALS
        val parts = mutableListOf<String>()
        val milliard = n / 1_000_000_000L
        val rest = n % 1_000_000_000L
        val million = rest / 1_000_000L
        val rest2 = rest % 1_000_000L
        val thousand = rest2 / 1_000L
        val rest3 = rest2 % 1_000L
        if (milliard != 0L) {
            parts.add(bigScale(milliard, mdMap.getValue(1L), mdMap.getValue(2L),
                pl.getValue("md3"), pl.getValue("md5"), egy))
        }
        if (million != 0L) {
            parts.add(bigScale(million, mnMap.getValue(1L), mnMap.getValue(2L),
                pl.getValue("mn3"), pl.getValue("mn5"), egy))
        }
        if (thousand != 0L) {
            when {
                thousand == 1L -> parts.add(thMap.getValue(1L))
                thousand == 2L -> parts.add(thMap.getValue(2L))
                thousand in 3..10 -> parts.add(under100(thousand, egy) + " " + pl.getValue("th3"))
                else -> parts.add(under1000(thousand, egy) + " " + pl.getValue("th5"))
            }
        }
        if (rest3 != 0L) parts.add(under1000(rest3, egy))
        return parts.joinToString(" و")
    }

    private fun digitsToWords(s: String, egy: Boolean): String {
        val dw = if (egy) DIGIT_WORDS_EGY else DIGIT_WORDS_MSA
        return s.map { dw.getValue((it - '0').toLong()) }.joinToString(" ")
    }

    // ---- سياقات الأرقام ------------------------------------------------------
    private val RE_WESTERN_GRP = Regex("\\b(\\d{1,3}(?:,\\d{3})+)\\b")
    private val RE_PERCENT = Regex("(\\d+(?:\\.\\d+)?)\\s*[%٪]")
    private val RE_DECIMAL = Regex("(?<![\\d.])(\\d+)\\.(\\d+)(?![\\d.])")
    private val RE_MULTIDOT = Regex("\\b(\\d+(?:\\.\\d+){2,})\\b")
    private val RE_INT = Regex("\\d+")

    private fun readDecimal(intPart: String, fracPart: String, egy: Boolean): String {
        if (fracPart.trimEnd('0') == "5") {
            val base = if (intPart.isNotEmpty()) under1000(intPart.toLong(), egy) else ""
            return (base + " ونص").trim()
        }
        val intW = if (intPart.isNotEmpty()) under1000(intPart.toLong(), egy) else "صفر"
        val fracW = digitsToWords(fracPart, egy)
        return intW + " فاصل " + fracW
    }

    fun convertNumbersIn(text: String, egy: Boolean): String {
        var t = RE_WESTERN_GRP.replace(text) { m -> m.groupValues[1].replace(",", "") }
        t = RE_PERCENT.replace(t) { m ->
            val num = m.groupValues[1]
            val words = if (num.contains('.')) {
                val p = num.split('.')
                readDecimal(p[0], p[1], egy)
            } else {
                under1000(num.toLong(), egy).ifEmpty { "صفر" }
            }
            words + " في المية"
        }
        t = RE_MULTIDOT.replace(t) { m ->
            m.groupValues[1].split('.').joinToString(" نقطة ") { digitsToWords(it, egy) }
        }
        t = RE_DECIMAL.replace(t) { m ->
            " " + readDecimal(m.groupValues[1], m.groupValues[2], egy) + " "
        }
        t = RE_INT.replace(t) { m -> " " + numberToArabicWords(m.value.toLong(), egy) + " " }
        return pySplit(t).joinToString(" ")
    }

    // ---- نقحرة لاتينية -------------------------------------------------------
    private val LATIN_DIGRAPHS = mapOf(
        "sh" to "ش", "ch" to "تش", "th" to "ث", "gh" to "غ", "ph" to "ف",
        "kh" to "خ", "oo" to "و", "ee" to "ي", "ck" to "ك", "qu" to "كو")
    private val LATIN_SINGLE = mapOf(
        'a' to 'ا', 'b' to 'ب', 'c' to 'ك', 'd' to 'د', 'e' to 'ي', 'f' to 'ف',
        'g' to 'ج', 'h' to 'ه', 'i' to 'ي', 'j' to 'ج', 'k' to 'ك', 'l' to 'ل',
        'm' to 'م', 'n' to 'ن', 'o' to 'و', 'p' to 'ب', 'q' to 'ك', 'r' to 'ر',
        's' to 'س', 't' to 'ت', 'u' to 'و', 'v' to 'ف', 'w' to 'و',
        'x' to "كس", 'y' to 'ي', 'z' to 'ز')
    private val LATIN_EXCEPTIONS = mapOf(
        "ok" to "أوكي", "okay" to "أوكي", "wifi" to "واي فاي",
        "wi-fi" to "واي فاي", "hello" to "ألو", "hi" to "هاي", "app" to "آب",
        "email" to "إيميل", "iphone" to "آيفون", "android" to "أندرويد",
        "windows" to "ويندوز", "google" to "جوجل", "youtube" to "يوتيوب",
        "facebook" to "فيسبوك", "deadline" to "ديدلاين", "meeting" to "ميتينج",
        "report" to "ريبورت", "update" to "أبديت", "download" to "دونلود",
        "upload" to "أبلود", "link" to "لينك", "post" to "بوست", "story" to "ستوري")
    private val LATIN_WORD = Regex("[A-Za-z]+")
    private val HAS_LATIN = Regex("[A-Za-z]")

    private fun translitWord(w: String): String {
        val wl = w.lowercase()
        LATIN_EXCEPTIONS[wl]?.let { return it }
        val out = StringBuilder()
        var i = 0
        while (i < wl.length) {
            val two = if (i + 2 <= wl.length) wl.substring(i, i + 2) else ""
            if (two.length == 2 && LATIN_DIGRAPHS.containsKey(two)) {
                out.append(LATIN_DIGRAPHS.getValue(two))
                i += 2
                continue
            }
            LATIN_SINGLE[wl[i]]?.let { out.append(it) }
            i += 1
        }
        return out.toString()
    }

    fun transliterateLatin(text: String): String {
        if (!HAS_LATIN.containsMatchIn(text)) return text
        return LATIN_WORD.replace(text) { translitWord(it.value) }
    }

    // ---- الترقيم --------------------------------------------------------------
    private val AR_COMMA = '،'    // \u060C
    private val AR_QMARK = '؟'   // \u061F
    private val AR_SEMI = '؛'    // \u061B
    private val RE_PUNCT_RUN = Regex("([.,!?؛:])\\1+")

    private fun attachStandalonePunct(text: String): String {
        val out = mutableListOf<String>()
        for (w in text.split(" ")) {
            if (w.isNotEmpty() && w.all { ".,!?؛:".contains(it) }) {
                if (out.isNotEmpty()) out[out.size - 1] += w
                else out.add(w)
            } else {
                out.add(w)
            }
        }
        return out.joinToString(" ")
    }

    private fun normalizePunctuation(text: String): String {
        var t = text.replace(AR_COMMA.toString(), ",")
            .replace(AR_QMARK.toString(), "?")
        t = RE_PUNCT_RUN.replace(t) { it.groupValues[1] }
        return t
    }

    fun normalizeText(rawText: String, dialect: String = "egy", egy: Boolean? = null): String {
        val isEgy = egy ?: (dialect != "msa")
        var text = rawText.map { EASTERN_DIGITS[it] ?: it.toString() }.joinToString("")
        text = expandPrefixMarkers(text)
        text = bindMarkersToWords(text)
        text = normalizePunctuation(text)
        text = convertNumbersIn(text, isEgy)
        text = attachStandalonePunct(text)
        text = transliterateLatin(text)
        return pySplit(text).joinToString(" ")
    }

    // ---- الإبقاء على العربية + الترقيم المدرب --------------------------------
    private val AR_AND_PUNCT = Regex("[^\u0621-\u063A\u0641-\u064A\u064B-\u0652 .,?!]")

    fun keepArabicAndPunct(text: String): String {
        var t = text.replace(TATWEEL.toString(), "")
        t = AR_AND_PUNCT.replace(t, " ")
        return pySplit(t).joinToString(" ")
    }

    private val LEAD_PUNCT = ".,!?؛:\"()«»$AR_COMMA$AR_QMARK$AR_SEMI-…"
    private val TAIL_PUNCT = "$LEAD_PUNCT%٪"

    fun restorePunctuation(rawNorm: String, cattOut: String): String {
        val rawWs = rawNorm.split(" ")
        val cattWs = cattOut.split(" ")
        if (rawWs.size != cattWs.size) return cattOut
        val out = mutableListOf<String>()
        for (k in rawWs.indices) {
            val r = rawWs[k]
            var i = 0
            var j = r.length
            while (i < j && LEAD_PUNCT.contains(r[i])) i++
            while (j > i && TAIL_PUNCT.contains(r[j - 1])) j--
            out.add(r.substring(0, i) + cattWs[k] + r.substring(j))
        }
        return out.joinToString(" ")
    }

    // ========================================================================
    // phonetise_buckwalter.py — التحويل والتفقيم
    // ========================================================================
    private val AR2BW = mapOf(
        'ب' to 'b', 'ذ' to '*', 'ط' to 'T', 'م' to 'm',
        'ت' to 't', 'ر' to 'r', 'ظ' to 'Z', 'ن' to 'n',
        'ث' to '^', 'ز' to 'z', 'ع' to 'E', 'ه' to 'h',
        'ج' to 'j', 'س' to 's', 'غ' to 'g', 'ح' to 'H',
        'ق' to 'q', 'ف' to 'f', 'خ' to 'x', 'ص' to 'S',
        'ش' to '$', 'د' to 'd', 'ض' to 'D', 'ك' to 'k',
        'أ' to '>', 'ء' to '\'', 'ئ' to '}', 'ؤ' to '&',
        'إ' to '<', 'آ' to '|', 'ا' to 'A', 'ى' to 'Y',
        'ة' to 'p', 'ي' to 'y', 'ل' to 'l', 'و' to 'w',
        'ً' to 'F', 'ٌ' to 'N', 'ٍ' to 'K', 'َ' to 'a',
        'ُ' to 'u', 'ِ' to 'i', 'ّ' to '~', 'ْ' to 'o')

    fun arabicToBuckwalter(word: String): String {
        val res = StringBuilder()
        for (letter in word) res.append(AR2BW[letter] ?: letter)
        return res.toString()
    }

    private val unambiguousConsonantMap = mapOf(
        'b' to "b", '*' to "*", 'T' to "T", 'm' to "m", 't' to "t", 'r' to "r",
        'Z' to "Z", 'n' to "n", '^' to "^", 'z' to "z", 'E' to "E", 'h' to "h",
        'j' to "j", 's' to "s", 'g' to "g", 'H' to "H", 'q' to "q", 'f' to "f",
        'x' to "x", 'S' to "S", '$' to "$", 'd' to "d", 'D' to "D", 'k' to "k",
        '>' to "<", '\'' to "<", '}' to "<", '&' to "<", '<' to "<")
    // القيم إما String أو List<String> (مثل JS) — انظر ambStr/ambList
    private val ambiguousConsonantMap = mapOf<Char, Any>(
        'l' to listOf("l", ""), 'w' to "w", 'y' to "y", 'p' to listOf("t", ""))
    private val maddaMap = mapOf(
        '|' to listOf(listOf("<", "aa"), listOf("<", "AA")))
    // القيم: 'a' → قائمة مسطحة [a, A]؛ البقية → قائمة قوائم (كما في JS)
    @Suppress("UNCHECKED_CAST")
    private val vowelMap = mapOf<Char, List<Any>>(
        'A' to listOf(listOf("aa", ""), listOf("AA", "")),
        'Y' to listOf(listOf("aa", ""), listOf("AA", "")),
        'w' to listOf(listOf("uu0", "uu1"), listOf("UU0", "UU1")),
        'y' to listOf(listOf("ii0", "ii1"), listOf("II0", "II1")),
        'a' to listOf("a", "A"),
        'u' to listOf(listOf("u0", "u1"), listOf("U0", "U1")),
        'i' to listOf(listOf("i0", "i1"), listOf("I0", "I1")))

    /** JS vowelMap[letter][k][idx] — قيمتها سلسلة ('a' مسطحة) أو قائمة (البقية) */
    private fun vIdx(letter: Char, k: Int, idx: Int): String {
        val v = vowelMap.getValue(letter)[k]
        return when (v) {
            is String -> v[idx].toString()
            is List<*> -> (v as List<String>)[idx]
            else -> throw IllegalStateException("vowelMap غير صالح")
        }
    }
    private fun vFlat(letter: Char, k: Int): String = vowelMap.getValue(letter)[k] as String
    private fun ambStr(c: Char): String = ambiguousConsonantMap.getValue(c) as String
    private fun ambList(c: Char): List<String> = ambiguousConsonantMap.getValue(c) as List<String>

    private val diacritics = listOf("o", "a", "u", "i", "F", "N", "K", "~")
    private val diacriticsWithoutShadda = listOf("o", "a", "u", "i", "F", "N", "K")
    private val emphatics = listOf("D", "S", "T", "Z", "g", "x", "q")
    private val forwardEmphatics = listOf("g", "x")
    private val consonants = listOf(
        ">", "<", "}", "&", "'", "b", "t", "^", "j", "H", "x",
        "d", "*", "r", "z", "s", "$", "S", "D", "T", "Z", "E", "g", "f", "q",
        "k", "l", "m", "n", "h", "|")
    private val punctuation = listOf(".", ",", "?", "!")

    private val fixedWords: Map<String, Any> = mapOf(
        "h*A" to listOf("h aa * aa", "h aa * a"),
        "h*h" to listOf("h aa * i0 h i0", "h aa * i1 h"),
        "h*An" to listOf("h aa * aa n i0", "h aa * aa n"),
        "h&lA'" to listOf("h aa < u0 l aa < i0", "h aa < u0 l aa <"),
        "*lk" to listOf("* aa l i0 k a", "* aa l i0 k"),
        "k*lk" to listOf("k a * aa l i0 k a", "k a * aa l i1 k"),
        "*lkm" to "* aa l i0 k u1 m",
        ">wl}k" to listOf("< u0 l aa < i0 k a", "< u0 l aa < i1 k"),
        "Th" to "T aa h a",
        "lkn" to listOf("l aa k i0 nn a", "l aa k i1 n"),
        "lknh" to "l aa k i0 nn a h u0",
        "lknhm" to "l aa k i0 nn a h u1 m",
        "lknk" to listOf("l aa k i0 nn a k a", "l aa k i0 nn a k i0"),
        "lknkm" to "l aa k i0 nn a k u1 m",
        "lknkmA" to "l aa k i0 nn a k u0 m aa",
        "lknnA" to "l aa k i0 nn a n aa",
        "AlrHmn" to listOf("rr a H m aa n i0", "rr a H m aa n"),
        "Allh" to listOf(
            "ll aa h i0", "ll aa h", "ll AA h u0", "ll AA h a", "ll AA h", "ll A"),
        "h*yn" to listOf("h aa * a y n i0", "h aa * a y n"),
        "nt" to "n i1 t",
        "fydyw" to "v i0 d y uu1",
        "lndn" to "l A n d u1 n")

    private fun isFixedWord(word: String, pronunciations: MutableList<MutableList<String>>) {
        // JS: lastLetter يبدأ سلسلة، ويصبح مصفوفة في فروع a/A/u/i/الساكن الواضح؛
        // إن لم يطابق أي فرع يبقى سلسلة الحرف نفسها (String.includes) — نحاكيها
        // بقائمة عنصر واحد حتى يظل الفحص تطابقًا كاملًا كما في السلوك الفعلي.
        var lastLetter: List<String> = emptyList()
        if (word.isNotEmpty()) {
            val c = word[word.length - 1]
            lastLetter = when {
                c == 'a' -> listOf("a", "A")
                c == 'A' -> listOf("aa")
                c == 'u' -> listOf("u0")
                c == 'i' -> listOf("i0")
                unambiguousConsonantMap.containsKey(c) ->
                    listOf(unambiguousConsonantMap.getValue(c))
                else -> listOf(c.toString())
            }
        }
        val wordConsonants = word.filter { "h*Ahn'>wl}kmyTtfd".contains(it) }
        val entry = fixedWords[wordConsonants] ?: return
        if (entry is List<*>) {
            @Suppress("UNCHECKED_CAST")
            for (pronunciation in entry as List<String>) {
                val last = pronunciation.split(" ").last()
                if (lastLetter.contains(last)) {
                    pronunciations.add(pronunciation.split(" ").toMutableList())
                }
            }
        } else {
            pronunciations.add((entry as String).split(" ").toMutableList())
        }
    }

    private fun preprocessUtterance(utterance: String): List<String> {
        var u = utterance.replace("AF", "F")
        u = u.replace(TATWEEL.toString(), "")
        u = u.replace("o", "")
        u = u.replace("aA", "A")
        u = u.replace("aY", "Y")
        u = u.replace(" A", " ")
        u = u.replace("F", "an")
        u = u.replace("N", "un")
        u = u.replace("K", "in")
        u = u.replace("|", ">A")
        u = u.replace("i~", "~i")
        u = u.replace("a~", "~a")
        u = u.replace("u~", "~u")
        u = Regex("Ai").replace(u, "<i")
        u = Regex("Aa").replace(u, ">a")
        u = Regex("Au").replace(u, ">u")
        u = Regex("^>([^auAw])").find(u)?.let { m ->
            u.replaceRange(m.range, ">a" + m.groupValues[1])
        } ?: u
        u = Regex(" >([^auAw ])").replace(u) { " >a" + it.groupValues[1] }
        u = Regex("<([^i])").replace(u) { "<i" + it.groupValues[1] }
        u = Regex("(\\S)(\\.|\\?|,|!)").replace(u) { it.groupValues[1] + " " + it.groupValues[2] }
        return u.split(" ")
    }

    /**
     * processWord — القلب التفقيمي (نقل حرفي للنسخة JS المثبتة تكافؤها).
     * يعيد String (إذا كانت الكلمة ترقيمًا) أو قائمة الفونيمات المختارة.
     */
    private fun processWord(word: String): Any {
        if (punctuation.contains(word)) return word
        val pronunciations = mutableListOf<MutableList<String>>()
        isFixedWord(word, pronunciations)
        var emphaticContext = false
        val w = "bb$word" + "ee"
        val phones = mutableListOf<Any>()
        var index = 2
        while (index < w.length - 2) {
            val letter = w[index]
            val letter1 = w[index + 1]
            val letter2 = w[index + 2]
            val letter_1 = w[index - 1]
            val letter_2 = w[index - 2]
            if ((consonants.contains(letter.toString()) || letter == 'w' || letter == 'y')
                && !(emphatics.contains(letter.toString()) || letter == 'r' || letter == 'l')
            ) {
                emphaticContext = false
            }
            if (emphatics.contains(letter.toString())) emphaticContext = true
            if (emphatics.contains(letter1.toString())
                && !forwardEmphatics.contains(letter1.toString())
            ) {
                emphaticContext = true
            }
            unambiguousConsonantMap[letter]?.let { phones.add(it) }
            if (letter == 'l') {
                if ((!diacritics.contains(letter1.toString())
                        && !vowelMap.containsKey(letter1))
                    && letter2 == '~'
                ) {
                    phones.add(ambList('l')[1])
                } else {
                    phones.add(ambList('l')[0])
                }
            }
            if (letter == '~' && letter_1 != 'w' && letter_1 != 'y' && phones.isNotEmpty()) {
                val last = phones[phones.size - 1]
                phones[phones.size - 1] = jsPlus(last, last)
            }
            if (letter == '|') {
                phones.add(maddaMap.getValue('|')[if (emphaticContext) 1 else 0])
            }
            if (letter == 'p') {
                if (diacritics.contains(letter1.toString())) {
                    phones.add(ambList('p')[0])
                } else {
                    phones.add(ambList('p')[1])
                }
            }
            if (vowelMap.containsKey(letter)) {
                if (letter == 'w' || letter == 'y') {
                    if (diacriticsWithoutShadda.contains(letter1.toString())
                        || letter1 == 'A' || letter1 == 'Y'
                        || ((letter1 == 'w' || letter1 == 'y')
                            && !(diacritics.contains(letter2.toString())
                                || letter2 == 'A' || letter2 == 'w' || letter2 == 'y'))
                        || (diacriticsWithoutShadda.contains(letter_1.toString())
                            && (consonants.contains(letter1.toString()) || letter1 == 'e'))
                    ) {
                        if ((letter == 'w' && letter_1 == 'u'
                                && !listOf("a", "i", "A", "Y").contains(letter1.toString()))
                            || (letter == 'y' && letter_1 == 'i'
                                && !listOf("a", "u", "A", "Y").contains(letter1.toString()))
                        ) {
                            phones.add(vIdx(letter, if (emphaticContext) 1 else 0, 0))
                        } else {
                            if (letter1 == 'A' && letter == 'w' && letter2 == 'e') {
                                phones.add(listOf(ambStr(letter), vIdx(letter, 0, 0)))
                            } else {
                                phones.add(ambStr(letter))
                            }
                        }
                    } else if (letter1 == '~') {
                        if (letter_1 == 'a'
                            || (letter == 'w' && (letter_1 == 'i' || letter_1 == 'y'))
                            || (letter == 'y' && (letter_1 == 'w' || letter_1 == 'u'))
                        ) {
                            phones.add(ambStr(letter))
                            phones.add(ambStr(letter))
                        } else {
                            phones.add(vIdx(letter, 0, 0))
                            phones.add(ambStr(letter))
                        }
                    } else {
                        if (emphaticContext) {
                            if ((consonants.contains(letter_1.toString())
                                    || letter_1 == 'u' || letter_1 == 'i') && letter1 == 'e'
                            ) {
                                phones.add(listOf(
                                    vIdx(letter, 1, 0), vIdx(letter, 1, 0).substring(1)))
                            } else {
                                phones.add(vIdx(letter, 1, 0))
                            }
                        } else {
                            if ((consonants.contains(letter_1.toString())
                                    || letter_1 == 'u' || letter_1 == 'i') && letter1 == 'e'
                            ) {
                                phones.add(listOf(
                                    vIdx(letter, 0, 0), vIdx(letter, 0, 0).substring(1)))
                            } else {
                                phones.add(vIdx(letter, 0, 0))
                            }
                        }
                    }
                }
                if (letter == 'u' || letter == 'i') {
                    if (emphaticContext) {
                        if ((unambiguousConsonantMap.containsKey(letter1) || letter1 == 'l')
                            && letter2 == 'e' && w.length > 7
                        ) {
                            phones.add(vIdx(letter, 1, 1))
                        } else {
                            phones.add(vIdx(letter, 1, 0))
                        }
                    } else {
                        if ((unambiguousConsonantMap.containsKey(letter1) || letter1 == 'l')
                            && letter2 == 'e' && w.length > 7
                        ) {
                            phones.add(vIdx(letter, 0, 1))
                        } else {
                            phones.add(vIdx(letter, 0, 0))
                        }
                    }
                }
                if (letter == 'a' || letter == 'A' || letter == 'Y') {
                    if (letter == 'A' && (letter_1 == 'w' || letter_1 == 'k')
                        && letter_2 == 'b'
                    ) {
                        phones.add(listOf("a", vIdx(letter, 0, 0)))
                    } else if (letter == 'A' && (letter_1 == 'u' || letter_1 == 'i')) {
                        // لا شيء
                    } else if (letter == 'A' && letter_1 == 'w' && letter1 == 'e') {
                        phones.add(listOf(vIdx(letter, 0, 0), vIdx(letter, 0, 1)))
                    } else if ((letter == 'A' || letter == 'Y') && letter1 == 'e') {
                        phones.add(listOf(
                            vIdx(letter, if (emphaticContext) 1 else 0, 0),
                            vFlat('a', if (emphaticContext) 1 else 0)))
                    } else {
                        phones.add(vIdx(letter, if (emphaticContext) 1 else 0, 0))
                    }
                }
            }
            index++
        }
        var possibilities = 1L
        for (letter in phones) if (letter is List<*>) possibilities *= (letter as List<*>).size
        for (i in 0 until possibilities) {
            pronunciations.add(mutableListOf())
            var iterations = 1L
            for (letter in phones) {
                if (letter is List<*>) {
                    val lst = letter as List<String>
                    val curIndex = ((i / iterations) % lst.size).toInt()
                    if (lst[curIndex].isNotEmpty()) {
                        pronunciations[pronunciations.size - 1].add(lst[curIndex])
                    }
                    iterations *= lst.size
                } else {
                    if ((letter as String).isNotEmpty()) {
                        pronunciations[pronunciations.size - 1].add(letter)
                    }
                }
            }
        }
        for (pronunciation in pronunciations) {
            var prevLetter = ""
            val toDelete = mutableListOf<Int>()
            for (i in pronunciation.indices) {
                val letter = pronunciation[i]
                if (listOf("aa", "uu0", "ii0", "AA", "UU0", "II0").contains(letter)
                    && prevLetter.lowercase() == letter.substring(1).lowercase()
                ) {
                    toDelete.add(i - 1)
                    pronunciation[i] = pronunciation[i - 1][0] + pronunciation[i - 1]
                }
                if (listOf("u0", "i0").contains(letter)
                    && prevLetter.lowercase() == letter.lowercase()
                ) {
                    toDelete.add(i - 1)
                    pronunciation[i] = pronunciation[i - 1]
                }
                if ((letter == "y" || letter == "w") && prevLetter == letter) {
                    pronunciation[i - 1] += pronunciation[i - 1]
                    toDelete.add(i)
                }
                prevLetter = letter
            }
            for (i in toDelete.indices.reversed()) {
                pronunciation.removeAt(toDelete[i])
            }
        }
        return pronunciations[0]
    }

    private fun processUtterance(utterance: String): String {
        val words = preprocessUtterance(utterance)
        val phonemes = mutableListOf<MutableList<String>>()
        for (word in words) {
            if (word == "-" || word == "sil") {
                phonemes.add(mutableListOf("sil"))
                continue
            }
            val phonemesWord = processWord(word)
            if (phonemesWord is String && punctuation.contains(phonemesWord)
                && phonemes.isNotEmpty()
            ) {
                // بايثون: phonemes[-1] += سلسلة → تمديد القائمة بأحرف السلسلة
                for (ch in phonemesWord) phonemes[phonemes.size - 1].add(ch.toString())
            } else if (phonemesWord is String && punctuation.contains(phonemesWord)) {
                // ترقيم أول كلمة: تُضاف أحرفها كعناصر
                phonemes.add(phonemesWord.map { it.toString() }.toMutableList())
            } else {
                @Suppress("UNCHECKED_CAST")
                phonemes.add(phonemesWord as MutableList<String>)
            }
        }
        return phonemes.joinToString(" + ") { it.joinToString(" ") }
    }

    // ========================================================================
    // tts_arabic/text/__init__.py — الرموز والتوكنز
    // ========================================================================
    private val DOUBLING_TOKEN = "_dbl_"
    private val EOS_TOKEN = "_eos_"
    private val SEPARATOR_TOKEN = "_+_"
    private val vowels = listOf(
        "aa", "AA", "uu0", "uu1", "UU0", "UU1", "ii0", "ii1",
        "II0", "II1", "a", "A", "u0", "u1", "U0", "U1", "i0", "i1", "I0", "I1")
    private val vowel_map = mapOf(
        "aa" to "aa", "AA" to "aa", "uu0" to "uu", "uu1" to "uu", "UU0" to "uu",
        "UU1" to "uu", "ii0" to "ii", "ii1" to "ii", "II0" to "ii", "II1" to "ii",
        "a" to "a", "A" to "a", "u0" to "u", "u1" to "u", "U0" to "u", "U1" to "u",
        "i0" to "i", "i1" to "i", "I0" to "i", "I1" to "i")
    val symbols = data.symbols

    fun tokensToIds(phonemes: List<String>): List<Int> = phonemes.map { p ->
        val id = data.phonToId[p]
            ?: throw IllegalArgumentException("رمز غير معروف: \"$p\"")
        id
    }

    fun phonemesToTokens(phonemes: String): List<String> {
        val list = phonemes.replace("sil", "")
            .replace("+", "_+_")
            .split(Regex("\\s+"))
            .filter { it.isNotEmpty() }
            .toMutableList()
        var i = 0
        while (i < list.size) {
            val phon = list[i]
            if (phon.length == 2 && !vowels.contains(phon)
                && phon[0] == phon[1]
            ) {
                list[i] = phon[0].toString()
                list.add(i + 1, DOUBLING_TOKEN)
                i++
            }
            if (vowels.contains(list[i])) list[i] = vowel_map.getValue(list[i])
            i++
        }
        list.add(SEPARATOR_TOKEN)
        list.add(EOS_TOKEN)
        return list
    }

    // ========================================================================
    // eqz_tokens.py — سياسة القاف v1
    // ========================================================================
    private fun skelVariants(s: String): Set<String> {
        val out = LinkedHashSet(listOf(s))
        if (s.startsWith("Al") && s.length > 3) out.add(s.substring(2))
        for (c in QAF_CLITICS) {
            if (s.startsWith(c.toString()) && s.length > 2) {
                out.add(s.substring(1))
                if (s.substring(1, 3) == "Al" && s.length > 4) out.add(s.substring(3))
            }
        }
        for (v in out.toList()) {
            if (v.endsWith("h") && v.length > 2) out.add(v.substring(0, v.length - 1) + "p")
        }
        for (v in out.toList()) {
            if (v.endsWith("A") && v.length > 2) out.add(v.substring(0, v.length - 1))
        }
        return out
    }

    private fun arSkelBuck(wordAr: String): String? {
        val w = pyStripChars(wordAr, ".,!?؟؛،:\"'()«»")
        if (!w.contains('ق')) return null
        val b = arabicToBuckwalter(w)
        var sk = ""
        for (c in b) if (!QAF_DIAC.contains(c)) sk += c
        if (sk.endsWith("h") && sk.length > 2) sk = sk.substring(0, sk.length - 1) + "p"
        return sk.ifEmpty { null }
    }

    private val QAF_MARKER_RE =
        Regex("([\u0621-\u063A\u0641-\u064A][\u0621-\u063A\u0641-\u064A\u064B-\u0652]*)\\s*\\{([^{}]{1,2})\\}")
    private val QAF_MARKER_TAG_RE = Regex("\\{([^{}]{1,2})\\}")
    private val PUNCT_SPACE_RE = Regex("\\s+([،؛,.!؟:…]+)")

    fun parseQafMarkers(text: String): Pair<String, Map<String, String>> {
        val actions = LinkedHashMap<String, String>()
        for (m in QAF_MARKER_RE.findAll(text)) {
            val word = m.groupValues[1]
            val letters = m.groupValues[2]
            var act: String? = if (letters.length == 1) MARKER_MAP[letters] else null
            if (act == null) {
                for (ch in letters) {
                    act = MARKER_MAP[ch.toString()]
                    if (act != null) break
                }
            }
            if (act != null) {
                val skel = arSkelBuck(word)
                if (skel != null) {
                    for (v in skelVariants(skel)) actions[v] = act
                }
            }
        }
        var clean = QAF_MARKER_TAG_RE.replace(text, " ")
        clean = pySplit(clean).joinToString(" ")
        clean = PUNCT_SPACE_RE.replace(clean) { it.groupValues[1] }
        return Pair(clean, actions)
    }

    private fun lookupAction(skel: String, actions: Map<String, String>?): String? {
        if (actions.isNullOrEmpty()) return null
        for (v in skelVariants(skel)) {
            if (actions.containsKey(v)) return actions[v]
        }
        return null
    }

    // [إصلاح فقد الألف بعد القاف — نفس إصلاح eqz_tokens.py]: '>' لا '<'
    private fun hamzaWord(w: String): String = w.replace("q~", ">").replace("q", ">")

    fun fixQafV1(buck: String, wordActions: Map<String, String>? = null): String {
        if (!buck.contains('q')) return buck
        val words = buck.split(" ").toMutableList()
        var hit = false
        for (i in words.indices) {
            val w = words[i]
            if (!w.contains('q')) continue
            var skel = ""
            for (c in w) {
                if (!QAF_DIAC.contains(c) && !QAF_PUNCT.contains(c)) skel += c
            }
            if (QAF_PROGRESSIVE_BAQR.containsMatchIn(skel)) {
                words[i] = hamzaWord(w)
                hit = true
                continue
            }
            val act = if (wordActions != null) lookupAction(skel, wordActions) else null
            if (act == "q") continue
            if (act == "g") {
                words[i] = w.replace("q", "j")
                hit = true
                continue
            }
            if (act == "h") {
                words[i] = hamzaWord(w)
                hit = true
                continue
            }
            val variants = skelVariants(skel)
            if (variants.any { FORCED_Q.contains(it) }) continue
            if (variants.any { FORCED_G.contains(it) }) {
                words[i] = w.replace("q", "j")
                hit = true
                continue
            }
            words[i] = hamzaWord(w)
            hit = true
        }
        return if (hit) words.joinToString(" ") else buck
    }

    fun fixQafMsa(buck: String, wordActions: Map<String, String>? = null): String {
        if (wordActions == null) return buck
        val words = buck.split(" ").toMutableList()
        var hit = false
        for (i in words.indices) {
            val w = words[i]
            if (!w.contains('q')) continue
            var skel = ""
            for (c in w) {
                if (!QAF_DIAC.contains(c) && !QAF_PUNCT.contains(c)) skel += c
            }
            val act = lookupAction(skel, wordActions)
            if (act == "q") continue
            if (act == "h") {
                words[i] = hamzaWord(w)   // '>' — نفس إصلاح الألف
                hit = true
            } else if (act == "g") {
                words[i] = w.replace("q", "j")
                hit = true
            }
        }
        return if (hit) words.joinToString(" ") else buck
    }

    // v1.0.1: توحيد كانوني لترتيب حركة/شدة (شدة أولًا)
    private val DIAC_SWAP_RE = Regex("([\u064B-\u0650])(\u0651)")

    fun normalizeDiacriticOrder(text: String): String =
        DIAC_SWAP_RE.replace(text) { it.groupValues[2] + it.groupValues[1] }

    fun toksMs(text: String): List<String> {
        val (clean, actions) = parseQafMarkers(text)
        val c2 = normalizeDiacriticOrder(clean)
        val buck = fixQafMsa(arabicToBuckwalter(c2), actions)
        return phonemesToTokens(processUtterance(buck))
    }

    fun toksEgy(text: String): List<String> {
        val (clean, actions) = parseQafMarkers(text)
        val c2 = normalizeDiacriticOrder(clean)
        val buck = fixQafV1(arabicToBuckwalter(c2), actions)
        val toks = phonemesToTokens(processUtterance(buck))
        return toks.map { EGY_SOUND_MAP[it] ?: it }
    }

    // ========================================================================
    // infer.py — prepare_text_rich + التطبيع النهائي
    // ========================================================================
    private fun diacriticDensity(text: String): Pair<Double, Int> {
        val letters = AR_LETTERS.findAll(text).count()
        if (letters == 0) return Pair(0.0, 0)
        var nD = 0
        for (c in text) {
            if (c >= '\u064B' && c <= '\u0652') nD++
        }
        return Pair(nD.toDouble() / letters, nD)
    }

    // infer.effective_diacritize_mode: كثافة < 0.30 → تشكيل تلقائي
    fun effectiveDiacritizeMode(rawText: String, mode: String, dialect: String = "egy"): String {
        if (mode == "egyptian" || mode == "fusha" || mode == "manual") return mode
        val (density, _) = diacriticDensity(keepArabicAndPunct(rawText))
        if (density >= 0.30) return "manual"
        return if (dialect == "msa") "fusha" else "egyptian"
    }

    private val FINAL_KEEP = Regex("[^\u0621-\u063A\u0641-\u064A\u064B-\u0652 .,?!{}]")

    private fun finalClean(text: String): String {
        var t = text.replace(TATWEEL.toString(), "")
        t = FINAL_KEEP.replace(t, " ")
        return pySplit(t).joinToString(" ")
    }

    /**
     * prepareTextRich — مطابق infer.prepare_text_rich (كما في منفذ JS
     * المثبت): التشكيل التلقائي عبر cattVocalize، واسترجاع الترقيم فوق
     * مخرج catt، ثم _final_clean. وضع egyptian = catt + restorePunctuation
     * (قواعد det المصرية الصارمة بايثون فقط — موثق في تقرير web-exp).
     */
    fun prepareTextRich(
        rawText: String,
        diacritizeMode: String = "auto",
        dialect: String = "egy",
        cattVocalize: ((String) -> String)? = null,
    ): PrepareResult {
        // الوضع «تلقائي»: حسم اللهجة على الخام مرة واحدة (مطابق infer.py)
        val dialectResolved = resolveDialect(rawText, dialect)
        val norm = normalizeText(rawText, dialectResolved)
        require(AR_LETTERS.containsMatchIn(norm)) { "النص لا يحتوي حروفًا عربية." }

        val wordsTags = splitMarkers(norm)
        val tags = wordsTags.map { it.second }
        val stripped = wordsTags.map { it.first }.joinToString(" ")
        val hasMarkers = tags.any { it.isNotEmpty() }

        val mode = effectiveDiacritizeMode(stripped, diacritizeMode, dialectResolved)
        var voc: String
        if (mode == "egyptian" || mode == "fusha") {
            val fn = cattVocalize
                ?: throw IllegalArgumentException("التشكيل التلقائي مطلوب لكن catt غير متاح")
            voc = pySplit(fn(stripped)).joinToString(" ")
            voc = restorePunctuation(stripped, voc)
        } else {
            voc = keepArabicAndPunct(stripped)
            require(AR_LETTERS.containsMatchIn(voc)) {
                "النص لا يحتوي حروفًا عربية بعد التنظيف."
            }
        }

        val vocWords = voc.split(" ")
        if (hasMarkers && vocWords.size == wordsTags.size) {
            voc = vocWords.mapIndexed { i, w ->
                if (wordsTags[i].second.isNotEmpty()) w + wordsTags[i].second else w
            }.joinToString(" ")
        }
        val text = finalClean(voc)
        return PrepareResult(
            text, mode == "egyptian" || mode == "fusha", mode, norm,
            hasMarkers, dialectResolved)
    }

    // ========================================================================
    // تقسيم النص الطويل (حدود جمل + سقف توكنز التدريب)
    // ========================================================================
    private val SENT_END = Regex("(?<=[.!؟?…])\\s+")
    private val CHUNK_LEAD_TRIM = Regex("^[ \\t\\r,.،؛;:…!؟?]+")
    private val CHUNK_TAIL_TRIM = Regex("[ \\t\\r,.،؛;:…!؟?]+$")

    fun nTokensOf(text: String, dialect: String): Int {
        val cleaned = keepArabicAndPunct(text)
        if (!AR_LETTERS.containsMatchIn(cleaned)) return 0
        val toks = if (dialect == "msa") toksMs(cleaned) else toksEgy(cleaned)
        return tokensToIds(toks).size
    }

    fun splitIntoChunks(
        rawText: String,
        dialect: String,
        maxTokens: Int = TRAIN_MAX_TOKENS,
    ): List<String> {
        val text = bindMarkersToWords(expandPrefixMarkers(rawText))
        val segments = text.split("\n").map { it.trim() }.filter { it.isNotEmpty() }
        val pieces = mutableListOf<String>()
        for (seg in segments) {
            for (p in SENT_END.split(seg)) {
                val clean = CHUNK_TAIL_TRIM.replace(
                    CHUNK_LEAD_TRIM.replaceFirst(p.trim(), ""), "")
                if (clean.isNotEmpty()) pieces.add(clean)
            }
        }
        val merged = mutableListOf<String>()
        for (p in pieces) {
            if (merged.isNotEmpty() && nTokensOf(p, dialect) < 6) {
                merged[merged.size - 1] += " " + p
            } else {
                merged.add(p)
            }
        }
        val chunks = mutableListOf<String>()
        for (p in merged) {
            if (nTokensOf(p, dialect) <= maxTokens) {
                chunks.add(p)
                continue
            }
            var sub = p.split(Regex("\\s*[,،؛;:]+\\s*")).map { it.trim() }
                .filter { it.isNotEmpty() }
            if (sub.size < 2) {
                val words = p.split(" ")
                sub = mutableListOf()
                var i = 0
                while (i < words.size) {
                    sub.add(words.subList(i, minOf(i + 12, words.size)).joinToString(" "))
                    i += 12
                }
            }
            for (s in sub) {
                if (nTokensOf(s, dialect) <= maxTokens) {
                    chunks.add(s)
                } else {
                    val words = s.split(" ")
                    val cur = mutableListOf<String>()
                    var curN = 0
                    for (w in words) {
                        val wn = nTokensOf(w, dialect)
                        if (cur.isNotEmpty() && curN + wn > maxTokens) {
                            chunks.add(cur.joinToString(" "))
                            cur.clear()
                            cur.add(w)
                            curN = wn
                        } else {
                            cur.add(w)
                            curN += wn
                        }
                    }
                    if (cur.isNotEmpty()) chunks.add(cur.joinToString(" "))
                }
            }
        }
        val mergeCap = if (maxTokens >= 20) maxTokens * 9 / 10 else maxTokens
        val merged14 = mutableListOf<String>()
        for (c in chunks) {
            if (merged14.isNotEmpty()
                && nTokensOf(merged14[merged14.size - 1] + " " + c, dialect) <= mergeCap
            ) {
                merged14[merged14.size - 1] += " " + c
            } else {
                merged14.add(c)
            }
        }
        return merged14.filter { AR_LETTERS.containsMatchIn(keepArabicAndPunct(it)) }
    }

    // ========================================================================
    // eqz_dialect.py — كشف اللهجة للوضع «تلقائي»
    // ========================================================================
    private val EGY_WORDS = mapOf(
        "دلوقتي" to 2, "دلوقت" to 2, "إزيك" to 2, "كده" to 2, "مش" to 2, "اللي" to 2,
        "بتاع" to 2, "بتاعت" to 2, "بتوع" to 2, "إيه" to 2, "مين" to 2, "فين" to 2,
        "ليه" to 2, "ازاي" to 2, "كام" to 2, "برضه" to 2, "مفيش" to 2, "يلا" to 2,
        "بص" to 2, "ماشي" to 2, "خلاص" to 2, "طب" to 2, "دول" to 2, "عشان" to 2,
        "لسه" to 2, "شوية" to 2, "عايز" to 2, "عايزة" to 2, "عايزين" to 2,
        "بقاله" to 2, "بقالها" to 2, "أهو" to 2, "معلش" to 2, "ومش" to 2, "فمش" to 2,
        "علي طول" to 2, "ولا يهمك" to 2,
        "أصلًا" to 1, "كتير" to 1, "حاجة" to 1, "حاجات" to 1, "خالص" to 1, "ده" to 1,
        "دي" to 1, "يعني" to 1, "قوي" to 1, "حالا" to 1, "بعدين" to 1, "كمان" to 1,
        "تمام" to 1, "لازم" to 1, "لازمة" to 1, "على طول" to 1)
    private val MSA_WORDS = mapOf(
        "الذي" to 2, "التي" to 2, "الذين" to 2, "اللذين" to 2, "اللاتي" to 2,
        "اللائي" to 2, "سوف" to 2, "حيث" to 2, "بينما" to 2, "عندما" to 2, "كما" to 2,
        "أيضًا" to 2, "أيضا" to 2, "كذلك" to 2, "بالتالي" to 2, "هؤلاء" to 2,
        "ذلك" to 2, "تلك" to 2, "أولئك" to 2, "إذ" to 2, "لكي" to 2, "فإن" to 2,
        "حيثما" to 2, "كلما" to 2, "سيتم" to 2, "وفقًا" to 2, "وفقا" to 2,
        "استنادًا" to 2, "استنادا" to 2, "بالإضافة" to 2, "علاوة" to 2, "بموجب" to 2,
        "إذن" to 1, "كي" to 1, "ومع" to 1, "غير" to 1, "هذا" to 1, "هذه" to 1, "قد" to 1,
        "لم" to 1, "لن" to 1, "ثم" to 1, "إن" to 1, "أن" to 1, "إنه" to 1, "أنه" to 1,
        "يتم" to 1, "يجب" to 1, "بشكل" to 1, "نحو" to 1, "خلال" to 1, "بناء" to 1,
        "إلا" to 1, "منذ" to 1, "عبر" to 1, "ضمن" to 1, "مما" to 1, "فيما" to 1)
    private data class EgyPattern(val re: Regex, val weight: Int, val cap: Int, val label: String)
    private val EGY_PATTERNS = listOf(
        EgyPattern(Regex("^بي[\u0621-\u064A]{3,}$"), 2, 4, "بي-الفعلية"),
        EgyPattern(Regex("^ه[ين][\u0621-\u064A]{3,}$"), 2, 4, "هـ-المستقبل"),
        EgyPattern(Regex("^م[\u0621-\u064A]{2,}ش$"), 2, 2, "ما...ش"),
        EgyPattern(Regex("^بت[\u0621-\u064A]{3,}$"), 1, 2, "بت-المخاطبة"))
    private val SENT_SPLIT_RE = Regex("(?<=[.!؟?…])\\s+")
    private val AR_WORD_RE = Regex("[\u0621-\u064A]+")
    private val AR_LETTERS_RE = Regex("[\u0621-\u063A\u0641-\u064A]")
    private val DIAC_RE = Regex("[\u064B-\u0652]")
    private val EGY_MIN = 2
    private val MSA_MIN = 3

    private fun dialectDensity(text: String): Double {
        val letters = AR_LETTERS_RE.findAll(text).count()
        if (letters == 0) return 0.0
        val nD = DIAC_RE.findAll(text).count()
        return nD.toDouble() / letters
    }

    private fun scoreDialect(words: List<String>): List<Any> {
        var egy = 0
        var msa = 0
        val egyHits = mutableListOf<String>()
        val msaHits = mutableListOf<String>()
        for (w in words) {
            if (EGY_WORDS.containsKey(w)) { egy += EGY_WORDS.getValue(w); egyHits.add(w) }
            if (MSA_WORDS.containsKey(w)) { msa += MSA_WORDS.getValue(w); msaHits.add(w) }
        }
        for (pat in EGY_PATTERNS) {
            var n = 0
            for (w in words) if (pat.re.containsMatchIn(w)) n++
            if (n > 0) {
                egy += minOf(n * pat.weight, pat.cap)
                egyHits.add(pat.label + "×" + n)
            }
        }
        return listOf(egy, msa, egyHits, msaHits)
    }

    /**
     * detectDialect — كشف لهجة جملة واحدة (مطابق eqz_dialect.detect_dialect).
     * القرار: egy إذا egy≥2 و egy>msa · msa إذا msa≥3 و msa>egy ·
     * احتياطي مصري عند الغموض.
     */
    fun detectDialect(text: String): DialectResult {
        if (text.isEmpty() || !AR_LETTERS_RE.containsMatchIn(text)) {
            return DialectResult("egy", 0, 0, 0.0,
                "نص فارغ/بلا عربية — احتياطي", emptyList(), emptyList())
        }
        val words = AR_WORD_RE.findAll(text).map { it.value }.toList()
        @Suppress("UNCHECKED_CAST")
        val sc = scoreDialect(words)
        var egy = sc[0] as Int
        var msa = sc[1] as Int
        val egyHits = sc[2] as MutableList<String>
        val msaHits = sc[3] as MutableList<String>
        val density = dialectDensity(text)
        if (density >= 0.60) { msa += 3; msaHits.add("تشكيل كامل") }
        else if (density >= 0.35) { msa += 2; msaHits.add("تشكيل كثيف") }
        if (egy >= EGY_MIN && egy > msa) {
            return DialectResult("egy", egy, msa, round3(density),
                "مؤشرات مصرية $egy مقابل $msa", egyHits, msaHits)
        }
        if (msa >= MSA_MIN && msa > egy) {
            return DialectResult("msa", egy, msa, round3(density),
                "مؤشرات فصحى $msa مقابل $egy", egyHits, msaHits)
        }
        return DialectResult("egy", egy, msa, round3(density),
            "غموض (مصري $egy / فصحى $msa) — احتياطي مصري", egyHits, msaHits)
    }

    private fun round3(x: Double): Double = Math.round(x * 1000.0) / 1000.0

    fun resolveDialect(text: String, dialect: String): String =
        if (dialect != "auto") dialect else detectDialect(text).dialect

    /**
     * splitIntoChunksAuto — تقسيم بوضع «تلقائي»: كشف اللهجة لكل جملة،
     * ثم تقسيم كل مجموعة جمل بنفس اللهجة عبر splitIntoChunks.
     */
    fun splitIntoChunksAuto(
        rawText: String,
        maxTokens: Int = TRAIN_MAX_TOKENS,
    ): List<Pair<String, String>> {
        val text = bindMarkersToWords(expandPrefixMarkers(rawText))
        val segments = text.split("\n").map { it.trim() }.filter { it.isNotEmpty() }
        val sentences = mutableListOf<String>()
        for (seg in segments) {
            for (p in SENT_SPLIT_RE.split(seg)) {
                val clean = CHUNK_TAIL_TRIM.replace(
                    CHUNK_LEAD_TRIM.replaceFirst(p.trim(), ""), "")
                if (clean.isNotEmpty()) sentences.add(clean)
            }
        }
        // كشف لكل جملة ودمج الجمل المتتالية بنفس اللهجة
        val groups = mutableListOf<Pair<String, String>>()   // text, dialect
        for (s in sentences) {
            val d = detectDialect(s).dialect
            if (groups.isNotEmpty() && groups[groups.size - 1].second == d) {
                groups[groups.size - 1] = Pair(groups[groups.size - 1].first + " " + s, d)
            } else {
                groups.add(Pair(s, d))
            }
        }
        val out = mutableListOf<Pair<String, String>>()
        for (g in groups) {
            for (c in splitIntoChunks(g.first, g.second, maxTokens)) {
                out.add(Pair(c, g.second))
            }
        }
        return out
    }
}
