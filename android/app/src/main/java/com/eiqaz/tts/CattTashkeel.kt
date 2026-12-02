package com.eiqaz.tts

/*
 * CattTashkeel.kt — منفذ Kotlin للمُشكِّل catt_eo (تشكيل تلقائي داخل التطبيق)
 * ===========================================================================
 * نقل حرفي لمنفذ JavaScript المثبت تكافؤه (web-exp/catt.js)، وهو نقل حرفي
 * لـ tts_arabic/vocalizer/models/catt/:
 *   - network.py::CATTModel.predict (جزء onnxruntime يُمرَّر من الخارج)
 *   - tashkeel_tokenizer_mod.py::TashkeelTokenizer
 *   - bw2ar.py (التحويل باكوالتير↔عربي)
 *   - utils.py (strip_tashkeel / strip_tatweel / remove_non_arabic)
 *
 * هذا الملف خالٍ من أي اعتماد أندرويدي — يعمل على JVM خالص — حتى يمكن
 * اختباره على الحاسوب بنفس fixtures المتصفح (expected_catt.json) عبر
 * جلسة onnxruntime حقيقية.
 */

/** جلسة catt — تُنفَّذ فوق أي جلسة ONNX Runtime (أندرويد أو JVM). */
fun interface CattRunner {
    /**
     * يشغّل catt_eo.onnx: مدخلات in_token_ids int64 [1, T]،
     * مخرجات out_token_ids float32 [1, T, nTags].
     */
    fun run(inputIds: LongArray): CattLogits
}

class CattLogits(val data: FloatArray, val timeSteps: Int, val nTags: Int)

// ============================================================================
// bw2ar.py — على مستوى الملف (يستخدمها الصنف المتداخل TashkeelTokenizer)
// ============================================================================
private val buck2uni = mapOf(
    '\'' to 'ء', '|' to 'آ', '>' to 'أ', '&' to 'ؤ',
    '<' to 'إ', '}' to 'ئ', 'A' to 'ا', 'b' to 'ب',
    'p' to 'ة', 't' to 'ت', 'v' to 'ث', 'j' to 'ج',
    'H' to 'ح', 'x' to 'خ', 'd' to 'د', '*' to 'ذ',
    'r' to 'ر', 'z' to 'ز', 's' to 'س', '$' to 'ش',
    'S' to 'ص', 'D' to 'ض', 'T' to 'ط', 'Z' to 'ظ',
    'E' to 'ع', 'g' to 'غ', '_' to 'ـ', 'f' to 'ف',
    'q' to 'ق', 'k' to 'ك', 'l' to 'ل', 'm' to 'م',
    'n' to 'ن', 'h' to 'ه', 'w' to 'و', 'Y' to 'ى',
    'y' to 'ي', 'F' to 'ً', 'N' to 'ٌ', 'K' to 'ٍ',
    'a' to 'َ', 'u' to 'ُ', 'i' to 'ِ', '~' to 'ّ',
    'o' to 'ْ', '`' to 'ٰ', '{' to 'ٱ')

private val uni2buck = LinkedHashMap<Char, String>().apply {
    for ((k, v) in buck2uni) put(v, k.toString())
    put('\ufefb', "lA")
    put('\ufef7', "l>")
    put('\ufef5', "l|")
    put('\ufef9', "l<")
}

private fun transliterateWord(inputWord: String, direction: String): String {
    val out = StringBuilder()
    for (char in inputWord) {
        if (direction == "bw2ar") {
            out.append(buck2uni[char] ?: char)
        } else {
            out.append(uni2buck[char] ?: char.toString())
        }
    }
    return out.toString()
}

private fun transliterateText(inputText: String, direction: String): String {
    val out = StringBuilder()
    for (w in inputText.split(" ")) out.append(transliterateWord(w, direction) + " ")
    return out.toString().removeSuffix(" ")
}

class CattTashkeel {

    // ========================================================================
    // utils.py
    // ========================================================================
    companion object {
        private const val FATHATAN = 'ً'    // \u064b
        private const val DAMMATAN = 'ٌ'    // \u064c
        private const val KASRATAN = 'ٍ'    // \u064d
        private const val FATHA = 'َ'       // \u064e
        private const val DAMMA = 'ُ'       // \u064f
        private const val KASRA = 'ِ'       // \u0650
        private const val SHADDA = 'ّ'     // \u0651
        private const val SUKUN = 'ْ'       // \u0652
        private const val TATWEEL = 'ـ'    // \u0640

        fun stripTashkeel(text: String): String {
            val cls = "[$FATHATAN$DAMMATAN$KASRATAN$FATHA$DAMMA$KASRA$SUKUN$SHADDA]"
            var t = Regex(cls).replace(text, "")
            t = t.replace("َ", "")     // \u064E (كما في catt.js)
            t = t.replace("ٱ", "")     // \u0671
            return t
        }

        fun stripTatweel(text: String): String = text.replace(TATWEEL.toString(), "")

        fun removeNonArabic(text: String): String {
            var t = stripTashkeel(text)
            t = stripTatweel(t)
            return Regex("[^\u0621-\u063A\u0641-\u064A ]").replace(t, " ")
                .trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
                .joinToString(" ")
        }
    }

    // ========================================================================
    // TashkeelTokenizer
    // ========================================================================
    private class TashkeelTokenizer {
        val letters: List<String> = listOf(
            "<PAD>", "<BOS>", "<EOS>",
            " ", "$", "&", "'", "*", "<", ">", "A", "D", "E", "H",
            "S", "T", "Y", "Z", "b", "d", "f", "g", "h", "j", "k", "l", "m", "n",
            "p", "q", "r", "s", "t", "v", "w", "x", "y", "z", "|", "}",
            "<MASK>")

        val noTashkeelTag = "<NT>"
        val tashkeelList: List<String> = listOf(
            "<PAD>", "<BOS>", "<EOS>", "<NT>", "<SD>", "<SDD>", "<SF>", "<SFF>",
            "<SK>", "<SKK>", "F", "K", "N", "a", "i", "o", "u", "~")

        val tashkeelMap = HashMap<String, Int>(tashkeelList.size)
        val lettersMap = HashMap<String, Int>(letters.size)

        val inverseTags = mapOf(
            "~a" to "<SF>", "~u" to "<SD>", "~i" to "<SK>", "~F" to "<SFF>",
            "~N" to "<SDD>", "~K" to "<SKK>")
        val tags = HashMap<String, String>(inverseTags.size)
        val shaddahLast = listOf("a~", "u~", "i~", "F~", "N~", "K~")
        val shaddahFirst = listOf("~a", "~u", "~i", "~F", "~N", "~K")
        val tahkeelChars = listOf("F", "N", "K", "a", "u", "i", "~", "o")

        init {
            tashkeelList.forEachIndexed { i, c -> tashkeelMap[c] = i }
            letters.forEachIndexed { i, c -> lettersMap[c] = i }
            for ((k, v) in inverseTags) tags[v] = k
        }

        fun cleanText(text: String): String {
            var t = text.replace(TATWEEL.toString(), "")
            t = t.replace("ٱ", "ا")
            t = Regex("[^\u0621-\u063A\u0640-\u0652\u0670\u0671\ufefb\ufef7\ufef5\ufef9 ]")
                .replace(t, " ")
            return t.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
                .joinToString(" ")
        }

        fun unifyShaddahPosition(textWithTashkeel: String): String {
            var t = textWithTashkeel
            for (i in shaddahFirst.indices) {
                t = t.replace(shaddahLast[i], shaddahFirst[i])
            }
            return t
        }

        fun splitTashkeelFromText(textWithTashkeelIn: String): List<Pair<String, String>> {
            var textWithTashkeel = cleanText(textWithTashkeelIn)
            textWithTashkeel = transliterateText(textWithTashkeel, "ar2bw")
            textWithTashkeel = textWithTashkeel.replace("`", "")
            textWithTashkeel = unifyShaddahPosition(textWithTashkeel)

            for (ch in tahkeelChars) {
                textWithTashkeel = textWithTashkeel.replace(ch + ch, ch)
            }

            val pairs = mutableListOf<Pair<String, String>>()
            for (i in textWithTashkeel.indices) {
                val cur = textWithTashkeel[i]
                val nxt = if (i + 1 < textWithTashkeel.length)
                    textWithTashkeel[i + 1] else null
                if (i < textWithTashkeel.length - 1
                    && !tashkeelMap.containsKey(cur.toString())
                    && nxt != null && tashkeelMap.containsKey(nxt.toString())
                ) {
                    if (nxt == '~') {
                        val nn = if (i + 2 < textWithTashkeel.length)
                            textWithTashkeel[i + 2] else null
                        if (nn != null && inverseTags.containsKey("~$nn")) {
                            pairs.add(Pair(cur.toString(), inverseTags.getValue("~$nn")))
                        } else {
                            pairs.add(Pair(cur.toString(), "~"))
                        }
                    } else {
                        pairs.add(Pair(cur.toString(), nxt.toString()))
                    }
                } else if (!tashkeelMap.containsKey(cur.toString())) {
                    pairs.add(Pair(cur.toString(), noTashkeelTag))
                }
            }
            val out = mutableListOf(Pair("<BOS>", "<BOS>"))
            out.addAll(pairs)
            out.add(Pair("<EOS>", "<EOS>"))
            return out
        }

        fun combineTashkeelWithText(pairs: List<Pair<String, String>>): String {
            val combined = mutableListOf<String>()
            for ((letter, tashkeel) in pairs) {
                combined.add(letter)
                if (tags.containsKey(tashkeel)) {
                    combined.add(tags.getValue(tashkeel))
                } else if (tashkeel != noTashkeelTag) {
                    combined.add(tashkeel)
                }
            }
            return combined.joinToString("")
        }

        fun encode(textWithTashkeel: String): Pair<LongArray, LongArray> {
            val pairs = splitTashkeelFromText(textWithTashkeel)
            val inputIds = pairs.map { p ->
                val id = lettersMap[p.first]
                    ?: throw IllegalArgumentException("حرف غير معروف للمشكل: ${p.first}")
                id.toLong()
            }
            val targetIds = pairs.map { p -> (tashkeelMap[p.second] ?: 0).toLong() }
            return Pair(inputIds.toLongArray(), targetIds.toLongArray())
        }

        fun filterTashkeel(tashkeel: List<String>): List<String> =
            tashkeel.mapIndexed { i, t ->
                when {
                    i != 0 && t == "<BOS>" -> noTashkeelTag
                    i != tashkeel.size - 1 && t == "<EOS>" -> noTashkeelTag
                    else -> t
                }
            }

        fun decode(inputIds: List<List<Long>>, targetIds: List<List<Long>>): List<String> {
            val arTexts = mutableListOf<String>()
            for (j in inputIds.indices) {
                var lettersL = inputIds[j].map { letters[it.toInt()] }
                var tashkeel = targetIds[j].map { tashkeelList[it.toInt()] }
                lettersL = lettersL.filter {
                    it != "<BOS>" && it != "<EOS>" && it != "<PAD>"
                }
                tashkeel = filterTashkeel(tashkeel)
                tashkeel = tashkeel.filter {
                    it != "<BOS>" && it != "<EOS>" && it != "<PAD>"
                }
                val n = minOf(lettersL.size, tashkeel.size)
                val pairs = mutableListOf<Pair<String, String>>()
                for (i in 0 until n) pairs.add(Pair(lettersL[i], tashkeel[i]))
                val bwText = combineTashkeelWithText(pairs)
                arTexts.add(transliterateText(bwText, "bw2ar"))
            }
            return arTexts
        }
    }

    private val tokenizer = TashkeelTokenizer()

    /**
     * predict — واجهة التشكيل: نص غير مشكول ← نص مشكول (نفس سلوك
     * CATTModel.predict). الجلسة تُمرَّر من الخارج (CattRunner).
     */
    fun predict(runner: CattRunner, text: String): String {
        val cleaned = removeNonArabic(text)
        var inputIds = tokenizer.encode(cleaned).first
        inputIds = inputIds.copyOfRange(1, inputIds.size - 1)   // [:, 1:-1] — نزع BOS/EOS

        val out = runner.run(inputIds)                           // [1, T, nTags]
        val yPred = IntArray(out.timeSteps)
        for (t in 0 until out.timeSteps) {
            var best = 0
            var bestV = -Float.MAX_VALUE
            val off = t * out.nTags
            for (k in 0 until out.nTags) {
                if (out.data[off + k] > bestV) {
                    bestV = out.data[off + k]
                    best = k
                }
            }
            yPred[t] = best
        }

        // المسافة تبقى بلا تشكيل (lettersMap[' '] == inputIds → <NT>)
        val spaceId = tokenizer.lettersMap.getValue(" ")
        val ntId = tokenizer.tashkeelMap.getValue(tokenizer.noTashkeelTag)
        for (i in inputIds.indices) {
            if (inputIds[i].toInt() == spaceId) yPred[i] = ntId
        }

        return tokenizer.decode(
            listOf(inputIds.toList()),
            listOf(yPred.map { it.toLong() }),
        )[0]
    }
}
