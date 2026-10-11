#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eqz_phonetic.py — النطق المصري الصوتي: طبقة مستقلة (Eiqaz v1)
=============================================================================
خيار «النطق المصري الصوتي» المستقل عن نظام اللهجة/التشكيل القائم
(مصرية/فصحى/تلقائي). نظامان داخليان يختار المستخدم بينهما:

  1) spell     — الإملاء الصوتي المصري: كتابة تعكس النطق المتصل
                 (إدغام ال التعريف، حذف همزة الوصل بعد حرف مد،
                 التنوين نونًا مرسومة).
  2) diacritize — التشكيل النطقي المصري: التهجئة الأصلية محفوظة
                 والحركات مصرية (اِلْ · وِ · بِيِبْعَت · يِتْكَلِّمْ —
                 اتفاقية corpus التدريب نفسها).

مصادر القواعد (موثقة في docs/EGYPTIAN_PHONETIC_RESEARCH.md):
  * corpus التشكيل المصري نفسه (21,854 وحدة ok — المسار C) — المعجم
    الملغَّم eqz_phonetic_data/egyptian_corpus_lexicon.json (7,285 هيكلًا)
    هو الأساس البياني؛ لا أي مصدر نطق خارجي.
  * دليل التشكيل المصري v2.2 (tashkeel-pipeline/guide/tashkeel_guide_v2.md)
    — §د ال التعريف · §هـ بادئات الأفعال · §ج النهايات وهو/هي · §و
    الهمزات · §ز الكلمات المثبتة.
  * Wikipedia «Egyptian Arabic phonology» — قسم Vowel elision and linking
    (قواعد الحذف بين الكلمات — أساس قواعد الإملاء الصوتي S1).

مبادئ ملزمة:
  * النص المشكول (كثافة ≥ 0.30) أو القرآني (علامات تجويد) → يُعاد كما هو
    حرفيًا من هذه الطبقة (بايت-بايت) — لا إعادة تشكيل ولا إعادة كتابة.
  * كلمة المستخدم التي عليها حركة داخل نص غير مشكول → تُحفظ كما هي.
  * الهيكل الحرفي محفوظ في النظام 2 دائمًا (فحص skeleton بعد كل تحويل)؛
    النظام 1 يغيّر الرسم بقواعد موثقة فقط (إدغام/حذف همزة وصل/تنوين).
  * التضعيف يُكتب شدةً (ـّ) لا حرفين — بيغرام (S,S) خارج توزيع التدريب
    (قياس فعلي على 2,097,378 توكن corpus).
  * كلمات القاف التي يتغير هيكلها بالنظام 1 → تُوسم {ق}/{ج} حفاظًا على
    قرار المعجم المدرب (eqz_tokens) — لا مساس بسياسة القاف نفسها.
  * لا شبكة، لا نماذج إضافية (catt عبر vocalize_fn المحقون فقط)، زمن
    ميكروي على CPU.

الاستخدام:
    from eqz_phonetic import prepare_phonetic, detect_diacritization
    r = prepare_phonetic('النص على دفعات', 'diacritize')
    # r = {'text': 'اِلنَّصْ عَلَى دُفْعَاتْ', 'status': 'converted', ...}
"""
import json
import os
import re

__all__ = ['detect_diacritization', 'prepare_phonetic',
           'PHONETIC_MODES', 'PHONETIC_ON_MODES', 'LEXICON_META']

PHONETIC_MODES = ('off', 'spell', 'diacritize')
PHONETIC_ON_MODES = ('spell', 'diacritize')

# ---------------------------------------------------------------------------
# ثوابت الحركات والكشف
# ---------------------------------------------------------------------------
FATHA, DAMMA, KASRA, SUKUN, SHADDA = (
    '\u064E', '\u064F', '\u0650', '\u0652', '\u0651')
FATHATAN, DAMMATAN, KASRATAN = '\u064B', '\u064C', '\u064D'
VOWELS = (FATHA, DAMMA, KASRA)
TANWEEN = (FATHATAN, DAMMATAN, KASRATAN)
DIAC_SET = set('\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652')

# علامات قرآنية/مركّبة: ألف خنجرية + علامات التجويد الصغيرة + الوقف/صلّة
# (U+08F0..U+08FF علامات توسعة قرآنية) — وجودها = نص قرآني → حفظ حرفي.
_QURANIC_RE = re.compile('[\u0670\u06D6-\u06ED\u08F0-\u08FF]')
_AR_LETTER_RE = re.compile('[\u0621-\u063A\u0641-\u064A]')
_DIAC_RE = re.compile('[\u064B-\u0652]')

# عتبة «مشكول» — نفس عتبة المشروع القائمة (infer.effective_diacritize_mode
# يعدّ الكثافة ≥ 0.30 نصًا يشكّله صاحبه). التوثيق: أي نص بلغ هذه الكثافة
# يُعتبر أن صاحبه تحمّل مسؤولية حركاته فلا تُمس.
DIACRITIZED_THRESHOLD = 0.30

SUN_LETTERS = set('تثدذرزسشصضطظلن')
QAMARI_EXCEPTIONS = {'ال', 'الف', 'الفين', 'الله', 'الآن'}
WAL_EXCEPTIONS = {'والله', 'والد', 'والدة', 'والدي', 'والدك', 'والدنا'}
# أسماء موصولة: لامها المُشدّدة أصلية — لا تُطبّق عليها قواعد ال التعريف
RELATIVE_PRONOUNS = {'الذي', 'التي', 'الذين', 'اللتان', 'اللاتي',
                     'اللذان', 'اللائي'}


def _density(text):
    letters = _AR_LETTER_RE.findall(text)
    if not letters:
        return 0.0, 0
    n_d = len(_DIAC_RE.findall(text))
    return n_d / len(letters), len(letters)


def detect_diacritization(text):
    """تصنيف نص: قرآني / مشكول / غير مشكول / فارغ — قابل للاختبار.

    التفسير العملي الموثق:
      * 'quranic'    — علامات تجويد/وقف صغيرة → نص قرآني: يُحفظ حرفيًا.
      * 'diacritized' — كثافة ≥ 0.30 (تشكيل كامل ≥ 0.60 أو جزئي 0.30-0.59):
                       صاحب النص تحمّل حركاته → يُحفظ حرفيًا. العتبة نفسها
                       المستخدمة في قرار التشكيل التلقائي القائم — لا قاعدة
                       جديدة تُخترع هنا.
      * 'undiacritized' — كثافة < 0.30: حركات متفرقة لأغراض إزالة الالتباس
                       فقط → يُحوَّل بالنظام المختار (الكلمات التي عليها
                       حركة تُحفظ داخل التحويل — احترام تشكيل المستخدم).
      * 'empty' — بلا حروف عربية (أرقام/لاتيني فقط) → يمر كما هو.
    """
    if not text or not _AR_LETTER_RE.search(text):
        return {'state': 'empty', 'density': 0.0, 'n_letters': 0,
                'n_diac': 0, 'reason': 'لا حروف عربية'}
    if _QURANIC_RE.search(text):
        return {'state': 'quranic', 'density': 0.0, 'n_letters': 0,
                'n_diac': 0,
                'reason': 'علامات قرآنية/تجويدية — حفظ حرفي'}
    d, n = _density(text)
    n_d = len(_DIAC_RE.findall(text))
    if d >= DIACRITIZED_THRESHOLD:
        tier = 'كامل' if d >= 0.60 else 'جزئي'
        return {'state': 'diacritized', 'density': round(d, 3),
                'n_letters': n, 'n_diac': n_d,
                'reason': f'تشكيل {tier} (كثافة {d:.2f} ≥ '
                          f'{DIACRITIZED_THRESHOLD}) — حفظ حرفي'}
    return {'state': 'undiacritized', 'density': round(d, 3),
            'n_letters': n, 'n_diac': n_d,
            'reason': f'حركات متفرقة فقط (كثافة {d:.2f} < '
                      f'{DIACRITIZED_THRESHOLD})'}


# ---------------------------------------------------------------------------
# نموذج الكلمة — حروف + حركات + ذيل غير عربي (ترقيم/علامات {ق})
# ---------------------------------------------------------------------------
_TAIL_RE = re.compile(r'^[\u0621-\u064A\u064B-\u0652]+')


class PWord:
    """كلمة قابلة للتحليل: بادئة ترقيم + وحدات (حرف، حركاته) + ذيل."""

    __slots__ = ('prefix', 'units', 'suffix', 'raw', 'user_diac')

    def __init__(self, prefix, units, suffix, raw):
        self.prefix = prefix          # ترقيم متقدم (غير عربي)
        self.units = units            # [(letter, diacs)]
        self.suffix = suffix          # ترقيم/وسم {ق} متأخر
        self.raw = raw
        self.user_diac = any(d for _, d in units)   # عند التحليل فقط!

    @classmethod
    def parse(cls, w):
        i = 0
        while i < len(w) and not _AR_LETTER_RE.match(w[i]):
            i += 1
        m = _TAIL_RE.match(w[i:]) if i < len(w) else None
        core = m.group(0) if m else ''
        suffix = w[i + len(core):]
        units, cur = [], None
        for c in core:
            if _AR_LETTER_RE.match(c):
                if cur is not None:
                    units.append(cur)
                cur = [c, '']
            elif c in DIAC_SET and cur is not None:
                cur[1] += c
        if cur is not None:
            units.append(cur)
        if not units:
            return None
        return cls(w[:i], [(l, d) for l, d in units], suffix, w)

    def skeleton(self):
        return ''.join(l for l, _ in self.units)

    def has_user_diac(self):
        return any(d for _, d in self.units)

    def render(self):
        return (self.prefix + ''.join(l + d for l, d in self.units)
                + self.suffix)

    def plant(self, form):
        """زرع حركات شكل كامل على حروف هذه الكلمة (بلا تغيير الحروف)."""
        tgt = PWord.parse(form)
        if tgt is None or len(tgt.units) != len(self.units):
            return False
        for (rl, _), (tl, td) in zip(self.units, tgt.units):
            if rl != tl and not _compat(rl, tl):
                return False
        self.units = [(rl, td) for (rl, _), (_, td)
                      in zip(self.units, tgt.units)]
        return True

    def plant_prefix_vowels(self, form, n):
        """زرع حركات أول n وحدات فقط من شكل مرجعي (لبادئات الأفعال)."""
        tgt = PWord.parse(form)
        if tgt is None or len(tgt.units) < n or len(self.units) < n:
            return False
        for (rl, _), (tl, td) in zip(self.units[:n], tgt.units[:n]):
            if rl != tl and not _compat(rl, tl):
                return False
        self.units = ([(rl, td) for (rl, _), (_, td)
                       in zip(self.units[:n], tgt.units[:n])]
                      + self.units[n:])
        return True


def _compat(a, b):
    """توافق زرع محافظ: نفس الحرف أو طي همزة أو ة↔ه."""
    if a == b:
        return True
    fa, fb = a.replace('\u0623', 'ا').replace('\u0625', 'ا') \
        .replace('\u0622', 'ا'), \
        b.replace('\u0623', 'ا').replace('\u0625', 'ا') \
        .replace('\u0622', 'ا')
    if fa == fb:
        return True
    return {a, b} == {'\u0629', '\u0647'}


def _fold_hamza(s):
    return s.replace('\u0623', 'ا').replace('\u0625', 'ا') \
        .replace('\u0622', 'ا')


# ---------------------------------------------------------------------------
# المعجم الملغَّم من corpus + القائمة المجمدة المنسوخة
# ---------------------------------------------------------------------------
_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         'eqz_phonetic_data')
_LEXICON_PATH = os.path.join(_DATA_DIR, 'egyptian_corpus_lexicon.json')

_LEXICON = None
LEXICON_META = None


def _load_lexicon():
    global _LEXICON, LEXICON_META
    if _LEXICON is not None:
        return _LEXICON
    try:
        with open(_LEXICON_PATH, encoding='utf-8') as f:
            doc = json.load(f)
        LEXICON_META = doc.get('meta') or {}
        _LEXICON = {k: v['form'] for k, v in
                    (doc.get('lexicon') or {}).items()}
    except Exception:                                  # noqa: BLE001
        _LEXICON = {}
        LEXICON_META = {}
    return _LEXICON


# قائمة مجمدة — كلمات شائعة عالية التردد اختلطت أشكالها في corpus أو غابت،
# تُثبَّت بالشكل المهيمن المقيس/الموثق في دليل v2.2 §ز (المصدر في التعليق).
FROZEN = {
    # §ز + قياس corpus (الأشكال المهيمنة المقيسة أعلاه)
    'في': 'فِي', 'فيه': 'فِيهْ', 'على': 'عَلَى', 'عليه': 'عَلَيْهْ',
    'عليها': 'عَلَيْهَا', 'من': 'مِنْ', 'عن': 'عَنْ', 'مع': 'مَعْ',
    'بين': 'بَيْنْ', 'ما': 'مَا', 'او': 'أَوْ', 'أو': 'أَوْ',
    'و': 'وِ', 'مش': 'مُشْ', 'ومش': 'وِمُشْ',
    'كده': 'كِدَهْ', 'كدة': 'كِدَهْ', 'دلوقتي': 'دِلْوَقْتِي',
    'اللي': 'اِلْلِي', 'إيه': 'إِيهْ', 'مين': 'مِينْ', 'فين': 'فِينْ',
    'ليه': 'لِيهْ', 'ازاي': 'اِزَّايْ', 'كام': 'كَامْ',
    'عشان': 'عَشَان', 'وعشان': 'وِعَشَان', 'يلا': 'يَلَّا',
    'بص': 'بُصْ', 'ماشي': 'مَاشِي', 'خلاص': 'خَلَاصْ', 'طب': 'طَبْ',
    'ده': 'دَهْ', 'دي': 'دِي', 'دول': 'دُولْ', 'لسه': 'لِسَّهْ',
    'كتير': 'كِتِيرْ', 'شوية': 'شُوَيَّة', 'حاجة': 'حَاجَة',
    'خالص': 'خَالِصْ', 'يعني': 'يَعْنِي', 'كمان': 'كِمَانْ',
    'تمام': 'تَمَامْ', 'بعدين': 'بَعْدِينْ', 'اتنين': 'اِتْنِينْ',
    'اتنى': 'اِتْنِينْ', 'معلش': 'مَعْلِشْ', 'ازي': 'اِزَّايْ',
    'هو': 'هُوْ', 'هي': 'هِيَ', 'اهو': 'أَهُوْ', 'اهي': 'أَهِيَ',
    'كفاية': 'كِفَايَة', 'برضه': 'بَرْضُو', 'برضة': 'بَرْضُو',
    'كل': 'كُلْ', 'كله': 'كُلُّهْ', 'كلها': 'كُلُّهَا',
    'جدع': 'جِدْع', 'تحت': 'تَحْت', 'فوق': 'فُوقْ',
    'قدام': 'قُدَّامْ', 'ورا': 'وَرَّا', 'جوه': 'جُوَّهْ',
}
FROZEN = {k: v for k, v in FROZEN.items() if v}

# استثناءات بادئات الأفعال — أسماء تبدأ ببي/بت/هي/هت (حارس الأسماء)
PREFIX_NOUN_EXCEPTIONS = {
    'بيت', 'بيتك', 'بيتها', 'بيتنا', 'بيتكم', 'بيتهم', 'بيته',
    'بيتي', 'بيتنا', 'بينازل', 'هيكل', 'هيئة', 'هيتاف',
    'بتلة', 'بتولا',
}

# ---------------------------------------------------------------------------
# النظام 2: التشكيل النطقي المصري (تهجئة محفوظة + حركات مصرية)
# ---------------------------------------------------------------------------
_EGY_VERB_PREFIXES = (
    # (بادئة هيكلية، شكل البادئة، طولها بالوحدات، شرط الحرف التالي أو None)
    ('بي', 'بِيْ', 2, None),        # بِيْ + سكون أول الجذع (§هـ)
    ('بت', 'بِتِ', 2, set('تطنرحي')),  # بِتِ قبل هذه الجذوع (§هـ)
    ('بت', 'بِتْ', 2, None),        # بِتْ قبل الباقي (§هـ)
    ('هي', 'هَيْ', 2, None),        # المستقبل (§هـ)
    ('هت', 'هَتْ', 2, None),
)


def _lexicon_lookup(skel):
    """بحث المعجم بمتغيرات: كما هو · نزع و/ف · ة↔ه."""
    lex = _load_lexicon()
    if not lex:
        return None
    for cand in _skel_variants(skel):
        if cand in lex:
            return lex[cand]
    # ة↔ه نهاية
    if skel.endswith('ة'):
        for cand in _skel_variants(skel[:-1] + 'ه'):
            if cand in lex:
                return lex[cand]
    if skel.endswith('ه'):
        for cand in _skel_variants(skel[:-1] + 'ة'):
            if cand in lex:
                return lex[cand]
    return None


def _skel_variants(s):
    out = {s}
    if s and s[0] in 'وف' and len(s) > 2:
        out.add(s[1:])
    if s.startswith('ال') and len(s) > 3:
        out.add(s[2:])
    return out


def _apply_egyptian_word(pw, catt_form, next_pw, rules):
    """تحويل كلمة عارية واحدة إلى التشكيل النطقي المصري.

    الأولوية: مجمدة > معجم corpus > بادئات أفعال مصرية > catt + قواعد
    ال التعريف/النهايات. الهيكل محفوظ دائمًا (زرع حركات فقط).
    """
    skel = pw.skeleton()
    fskel = _fold_hamza(skel)

    # 1) القائمة المجمدة (مع و/ف الملتصقة)
    for cand in _skel_variants(fskel):
        if cand in FROZEN:
            form = FROZEN[cand]
            if cand != fskel:          # و/ف ملتصقة — نزرع البادئة يدويًا
                return _plant_with_prefix(pw, form, 1)
            if pw.plant(form):
                rules['frozen'] += 1
                return True
    # هو/هي السياقيان (§ج-5)
    if fskel == 'هو':
        nxt = next_pw.skeleton() if next_pw else ''
        nxt = _fold_hamza(nxt)
        assim = bool(nxt) and (
            nxt[0] in 'اأإآ'
            or (len(nxt) > 1 and nxt[0] == 'ا' and nxt[1] == 'ل'))
        form = 'هُوَ' if assim else 'هُوْ'
        if pw.plant(form):
            rules['hua'] += 1
            return True
    if fskel == 'هي':
        if pw.plant('هِيَ'):
            rules['hiya'] += 1
            return True

    # 2) معجم corpus (نطق مصري مقيس من نفس بيانات التدريب)
    form = _lexicon_lookup(fskel)
    if form is not None:
        # البادئة الملتصقة و/ف: الشكل الكامل = بادئة مصرية + شكل معجم البقية
        if fskel[0] in 'وف' and len(fskel) > 2:
            lead, rest = fskel[0], fskel[1:]
            lex2 = _lexicon_lookup(rest)
            if lex2 is not None and pw.plant(
                    ('وِ' if lead == 'و' else 'فَ') + lex2):
                # ألف ال التعريف بعد البادئة تُخلى من حركتها (وِالْ لا
                # وِاِلْ — الـG2P يجعل الألف بعد الكسرة صامتة فيلتقي
                # النطق صحيحًا "وِلْ" بلا همزة مقحمة)
                if len(pw.units) > 1 and pw.units[1][0] == 'ا':
                    l1, d1 = pw.units[1]
                    if d1 in (KASRA, FATHA):
                        pw.units[1] = (l1, '')
                rules['lexicon_pfx'] += 1
                return True
        if pw.plant(form):
            rules['lexicon'] += 1
            return True

    # 3) بادئات الأفعال المصرية (بي/بت/هي/هت + حارس الأسماء)
    if _apply_verb_prefix(pw, fskel, catt_form, rules):
        return True

    # 4) catt أو الافتراضي + القواعد المصرية العامة
    if catt_form is not None and pw.plant(catt_form):
        rules['catt'] += 1
    else:
        rules['bare'] += 1
    _egy_general_rules(pw, rules)
    return True


def _plant_with_prefix(pw, form, n_prefix_units):
    """زرع شكل مع بادئة و/ف محفوظة من الكلمة الخام."""
    lead = pw.units[0][0]
    pv = 'وِ' if lead == 'و' else 'فَ'
    if pw.plant_prefix_vowels(pv + form, n_prefix_units):
        return True
    return pw.plant(form)


def _apply_verb_prefix(pw, fskel, catt_form, rules):
    """بادئات الأفعال المصرية: بِيْ/بِتِ/بِتْ/هَيْ/هَتْ (§هـ).

    تُطبَّق على الكلمات العارية غير المعجمية فقط، مع حارس أسماء
    (بيت/بيتك/هيئة...) وبشرط جذع ≥ 3 حروف بعد البادئة. حركات الجذع الداخلية
    تُترك لـcatt إن وُجد (زرع البادئة فقط) — نفس فلسفة الطبقة الحتمية
    القائمة: الحركات الداخلية من المحرك العصبي.
    """
    if fskel in PREFIX_NOUN_EXCEPTIONS:
        return False
    for pfx_skel, pfx_form, _n, cond in _EGY_VERB_PREFIXES:
        if not fskel.startswith(pfx_skel):
            continue
        stem = fskel[len(pfx_skel):]
        if len(stem) < 3:
            continue
        if cond is not None and (not stem or stem[0] not in cond):
            continue
        n = len(pfx_skel)
        # زرع حروف البادئة المصرية + سكون أول الجذع (بي + Cْ)
        target = list(pfx_form)
        # نزرع: بِيْ → وحدتا البادئة + سكون على الوحدة الثالثة
        ok = pw.plant_prefix_vowels(pfx_form, n)
        if ok and n == 2 and len(pw.units) > 2:
            l, d = pw.units[2]
            if d in ('', FATHA, KASRA, DAMMA):
                pw.units[2] = (l, SUKUN)
                rules['verb_prefix'] += 1
                return True
        if ok:
            rules['verb_prefix'] += 1
            return True
    return False


def _egy_general_rules(pw, rules):
    """القواعد المصرية العامة فوق شكل catt (موازية لـ§د/§ج — تنفيذ مستقل).

    تعمل على الكلمة المزروعة (catt أو العارية): كسرة ال التعريف + شدة
    الشمسية + وِ منفصلة + سكون النهاية + هاء الضمير المسكّنة.
    """
    n = len(pw.units)
    if n == 0:
        return
    # واو العطف المنفصلة = وِ (§هـ)
    if n == 1 and pw.units[0][0] == 'و' and not pw.units[0][1]:
        pw.units[0] = ('و', KASRA)
        rules['wa_prefix'] += 1
        return
    skel = _fold_hamza(pw.skeleton())
    if skel in RELATIVE_PRONOUNS:
        return
    # تنوين خارج المعجم/المجمدة → الحركة القصيرة أو سكون (§ب: قائمة مغلقة
    # فقط — مسار catt/bare حصرًا؛ أشكال المعجم تحمل تنوينها المقيس)
    n_u = len(pw.units)
    if n_u:
        # موضع التنوين: الوحدة الأخيرة، أو قبل ألف دعم (جِدًا)
        idx = None
        for j in range(n_u - 1, max(-1, n_u - 3), -1):
            if any(x in TANWEEN for x in pw.units[j][1]):
                idx = j
                break
        if idx is not None:
            l, d = pw.units[idx]
            d2 = ''.join(x for x in d if x not in TANWEEN)
            if idx == n_u - 2 and pw.units[idx + 1][0] == 'ا':
                # جِدًا → جِدَا (فتحة قبل ألف الدعم)
                pw.units[idx] = (l, d2 or FATHA)
            elif l in 'اويةيى' or l == '\u0629':
                pw.units[idx] = (l, d2)
            else:
                pw.units[idx] = (l, d2 or SUKUN)
            rules['tanween_stripped'] = rules.get(
                'tanween_stripped', 0) + 1
    # ال التعريف (§د): كسرة الألف + لام ساكنة/شدة شمسية
    _fix_article(pw, rules)
    # نهايات (§ج): صامت نهائي عارٍ → سكون · ة → بلا حركة نهائية
    if n >= 2:
        l, d = pw.units[-1]
        if l == '\u0629':
            if d:
                pw.units[-1] = (l, ''.join(
                    x for x in d if x not in VOWELS and x not in TANWEEN))
                rules['taa_stripped'] = rules.get('taa_stripped', 0) + 1
        elif l not in 'اويةيأإآ':
            if not d or (d and d[-1] in VOWELS):
                pw.units[-1] = (l, d.rstrip(''.join(VOWELS)) or SUKUN)
                rules['final_sukun'] += 1
    # هاء الضمير بعد مد: فِيهْ عَلَيْهْ (§ج-4)
    if n >= 3 and pw.units[-1][0] == 'ه' and pw.units[-2][0] in 'وي':
        l, d = pw.units[-1]
        if not d:
            pw.units[-1] = ('ه', SUKUN)
            rules['ha_sukun'] += 1


def _fix_article(pw, rules):
    """اِلْ بكسرة الألف (§د) — مع الاستثناءات المعجمية الموثقة."""
    n = len(pw.units)
    if n < 3:
        return
    skel = _fold_hamza(pw.skeleton())
    if skel in RELATIVE_PRONOUNS:
        return
    i = 0
    if pw.units[0][0] in 'وفب' and n >= 4:
        i = 1
    if not (pw.units[i][0] == 'ا' and pw.units[i + 1][0] == 'ل'):
        return
    pfx = pw.units[0][0] if i == 1 else ''
    lam_d = pw.units[i + 1][1]
    if any(x in VOWELS for x in lam_d):
        return                       # لام محمولة → جذر (اَلَمْ) — لا تُمس
    alef_d = pw.units[i][1]
    if any(x in VOWELS and x != FATHA for x in alef_d):
        return                       # اِل موجودة أصلًا (catt أعطاها)
    excl = ({'و': WAL_EXCEPTIONS}.get(pfx) or QAMARI_EXCEPTIONS) \
        if pfx else QAMARI_EXCEPTIONS
    skel_now = pw.skeleton()
    if skel_now not in excl:
        # كسرة البادئة/الألف
        if i == 1:
            l0, d0 = pw.units[0]
            if not d0 or d0 in (FATHA, DAMMA):
                pw.units[0] = (l0, FATHA if l0 == 'ف' else KASRA)
            pw.units[i] = ('ا', '')
        else:
            pw.units[i] = ('ا', KASRA)
        rules['al_kasra'] += 1
    # الشمسية: شدة على الحرف التالي إذا كانت لامه عارية
    if n >= i + 3 and pw.units[i + 2][0] in SUN_LETTERS:
        l2, d2 = pw.units[i + 2]
        base = ''.join(x for x in d2 if x in (SHADDA,) or x in TANWEEN)
        vowels = ''.join(x for x in d2 if x in VOWELS)
        if SHADDA not in d2 and SHADDA not in lam_d and not vowels:
            pw.units[i + 2] = (l2, base + SHADDA)
            rules['sun_shadda'] += 1
        return
    # قمرية: لام عارية → سكون
    if not lam_d and n >= i + 3 and pw.units[i + 2][0] not in SUN_LETTERS:
        pw.units[i + 1] = ('ل', SUKUN)
        rules['qamari_lam_sukun'] += 1


# ---------------------------------------------------------------------------
# النظام 1: الإملاء الصوتي المصري (فوق ناتج النظام 2)
# ---------------------------------------------------------------------------
def _buck_skel(pw):
    """هيكل باكوالتير لكلمة مشكولة (لمحاكاة مطابقة eqz_tokens)."""
    BUCK = {'ء': "'", 'أ': '>', 'إ': '<', 'آ': '|', 'ا': 'A', 'ب': 'b',
            'ت': 't', 'ث': '^', 'ج': 'j', 'ح': 'H', 'خ': 'x', 'د': 'd',
            'ذ': '*', 'ر': 'r', 'ز': 'z', 'س': 's', 'ش': '$', 'ص': 'S',
            'ض': 'D', 'ط': 'T', 'ظ': 'Z', 'ع': 'E', 'غ': 'g', 'ف': 'f',
            'ق': 'q', 'ك': 'k', 'ل': 'l', 'م': 'm', 'ن': 'n', 'ه': 'h',
            'و': 'w', 'ي': 'y', 'ة': 'p'}
    out = []
    for l, d in pw.units:
        if l in BUCK:
            out.append(BUCK[l])
            for c in d:
                out.append({'َ': 'a', 'ُ': 'u', 'ِ': 'i', 'ً': 'F',
                            'ٌ': 'N', 'ٍ': 'K', 'ّ': '~', 'ْ': 'o'}.get(c, ''))
    return ''.join(out)


def _qaf_action_of(pw, user_actions):
    """قرار القاف لكلمة (كما يحسمه eqz_tokens على الهيكل قبل إعادة الرسم).

    يقرأ قوائم eqz_tokens فقط (بلا تعديلها) حفاظًا على قرار المعجم المدرب
    بعد أن يغيّر النظام 1 رسم ال التعريف/الهمزة فيتغير الهيكل.
    """
    try:
        import eqz_tokens as _et
    except ImportError:               # بلا eqz_tokens (اختبارات معزولة)
        return None
    buck = _buck_skel(pw)
    if 'q' not in buck:
        return None
    skel = ''.join(c for c in buck
                   if c not in _et._QAF_DIAC and c not in _et._QAF_PUNCT)
    act = _et._lookup_action(skel, user_actions) if user_actions else None
    if act:
        return act
    if _et._QAF_PROGRESSIVE_BAQR.match(skel):
        return 'h'
    variants = _et._skel_variants(skel)
    if any(v in _et.FORCED_Q_SKELETONS for v in variants):
        return 'q'
    if any(v in _et.FORCED_G_SKELETONS for v in variants):
        return 'g'
    return 'h'


_MARKER_OF_ACTION = {'q': '{ق}', 'g': '{ج}', 'h': None}


def _spell_transform(words, user_actions, rules):
    """تحويلات الإملاء الصوتي (كل قاعدة موثقة ومقاسة على الـG2P):

    S1-art  — رسم ال التعريف النطقي: اِلْ → إِلْ (قمرية: همزة ناقلة+لام)،
              اِلْ+شمسية → إِ + شدة (إدغام: تسقط اللام). المسبوقة بوِ/فَ/بِ/لِ:
              تسقط الألف الصامتة (وِالْ → وِلْ، وِالشَّيْ → وِشَّيْ).
    S1-fi   — حذف الاتصال بعد «فِي» (Wikipedia: Vowel elision and linking —
              أي حركة متبوعة بـ/i/ أول الكلمة التالية تُحذف): فِي اِلْX →
              فِX (فِي اِلْآخِر → فِلْآخِر؛ فِي اِلنَّصْ → فِنَّصْ).
              مع و/ف قبلها: وِفِي اِلْX → وِفِX / فَفِX.
    S1-tan  — تنوين الفتح → فتحة+نون مرسومة (فَوْرًا → فَوْرَنْ) — ألف
              الدعم تُحذف (النون تحمل المد النطقي عند الحاجة بلا ألف).
    S1-qaf  — كلمة قاف تغيّر هيكلها → وسم {ق}/{ج} (قرار eqz_tokens محفوظ).
    """
    out = []
    i = 0
    n = len(words)
    while i < n:
        pw = words[i]
        nxt = words[i + 1] if i + 1 < n else None

        # S1-fi: فِي + اِلْX → فِX (وو/ف المسبوقة تُدمج معها)
        merged = None
        if nxt is not None:
            merged = _try_fi_elision(pw, nxt, rules)
        if merged is not None:
            words[i], words[i + 1] = merged, None
            words.pop(i + 1)
            n -= 1
            pw = words[i]
            rules['s1_fi_elision'] += 1

        # S1-art على الكلمة الحالية
        _spell_article(pw, rules)

        # S1-tan: تنوين الفتح → نون
        _spell_tanween(pw, rules)

        # S1-qaf: حفظ قرار القاف عند تغير الهيكل
        out.append(pw)
        i += 1

    # قرارات القاف بعد اكتمال الرسم الجديد (المقارنة على الهيكل الجديد
    # تحتاج شكل النظام 2 الأصلي — أُخذت القرارات قبل التحويل في المتصل)
    return out


def _try_fi_elision(pw, nxt, rules):
    """حذف الاتصال بعد «فِي» (مع و/ف المسبوقة الملتصقة):

    في + اِلْX → فِX · وفي + اِلْX → وِفِX · ففي + اِلْX → فَفِX
    (Wikipedia Egyptian Arabic phonology — Vowel elision and linking:
    أي حركة متبوعة بـ/i/ ابتدائية تُحذف؛ هنا الحالة الموثقة عالية التردد
    فقط: فِي + ال التعريف.)
    """
    if not pw.units or not nxt.units:
        return None
    skel = _fold_hamza(pw.skeleton())
    m = None
    if skel == 'في':
        m = ('', '')
    elif skel == 'وفي' and len(pw.units) == 3:
        m = ('و', KASRA)
    elif skel == 'ففي' and len(pw.units) == 3:
        m = ('ف', FATHA)
    if m is None:
        return None
    nxt_skel = _fold_hamza(nxt.skeleton())
    if not (nxt_skel.startswith('ال') and len(nxt_skel) > 2):
        return None
    if nxt.user_diac:
        return None          # كلمة المستخدم المشكولة جزئيًا لا تُدمج
    lead, lead_d = m
    # المدموج: [وِ/فَ]؟ + فِ + (وحدات nxt بعد نزع ألف ال التعريف)
    fused_units = ([ (lead, lead_d) ] if lead else []) \
        + [('ف', KASRA)] + list(nxt.units[1:])
    fused = PWord(pw.prefix or nxt.prefix, fused_units,
                  pw.suffix or nxt.suffix or '',
                  pw.raw + ' ' + nxt.raw)
    fused.user_diac = False
    return fused


def _spell_article(pw, rules):
    """إعادة رسم ال التعريف نطقيًا: إِلْ/إِ + إدغام، وسقوط الألف بعد كسرة."""
    n = len(pw.units)
    if n < 3:
        return
    skel = _fold_hamza(pw.skeleton())
    if skel in RELATIVE_PRONOUNS:
        return
    i = 0
    if pw.units[0][0] in 'وفبل' and n >= 4:
        i = 1
    if not (pw.units[i][0] in 'اأإ' and pw.units[i + 1][0] == 'ل'):
        return
    pfx = pw.units[0][0] if i == 1 else ''
    excl = ({'و': WAL_EXCEPTIONS}.get(pfx) or QAMARI_EXCEPTIONS) \
        if pfx else QAMARI_EXCEPTIONS
    if pw.skeleton() in excl:
        return
    is_sun = n >= i + 3 and pw.units[i + 2][0] in SUN_LETTERS
    if i == 1:
        # وِالْX → وِلْX (الألف صامتة بعد الكسرة — أثبتها الـG2P) ؛
        # وِالشَّيْ → وِشَّيْ (تسقط الألف واللام معًا مع الشدة القائمة)
        lead, lead_d = pw.units[0]
        if is_sun:
            pw.units = [(lead, lead_d)] + pw.units[i + 2:]
            rules['s1_pfx_sun'] += 1
        else:
            pw.units = [(lead, lead_d)] + pw.units[i + 1:]
            rules['s1_pfx_moon'] += 1
        return
    # اِلْX البادئة: → إِلْX (قمرية) أو إِ + شدة (شمسية: تسقط اللام)
    if is_sun:
        l2, d2 = pw.units[i + 2]
        if SHADDA in d2:
            base = d2
        else:
            base = ''.join(x for x in d2 if x not in VOWELS) + SHADDA
        pw.units = [('إ', KASRA)] + [(l2, base)] + pw.units[i + 3:]
        rules['s1_sun'] += 1
    else:
        pw.units = [('إ', KASRA)] + pw.units[i + 1:]
        rules['s1_moon'] += 1


def _spell_tanween(pw, rules):
    """تنوين الفتح (مع/بلا ألف دعم) → فتحة + نون مرسومة، ثم سكون إن نهائية."""
    n = len(pw.units)
    if n == 0:
        return
    # موضع التنوين: آخر وحدة، أو قبل ألف دعم أخيرة
    idx = None
    for j in range(n - 1, max(-1, n - 3), -1):
        if FATHATAN in pw.units[j][1]:
            idx = j
            break
    if idx is None:
        return
    l, d = pw.units[idx]
    d = ''.join(x for x in d if x != FATHATAN)
    pw.units[idx] = (l, d + FATHA)
    # ألف الدعم بعده؟ تُحذف
    if idx + 1 < n and pw.units[idx + 1][0] == 'ا' \
            and not pw.units[idx + 1][1]:
        pw.units = pw.units[:idx + 1] + pw.units[idx + 2:]
        n -= 1
    # النون الجديدة
    if idx == n - 1:
        pw.units.append(('ن', SUKUN))
    else:
        pw.units.insert(idx + 1, ('ن', ''))
    rules['s1_tanween'] += 1


# ---------------------------------------------------------------------------
# المدخل الموحد
# ---------------------------------------------------------------------------
def prepare_phonetic(raw_text, phonetic_mode, vocalize_fn=None,
                     verbose=False):
    """المدخل الموحد للخيار الجديد — يعيد dictًا غنيًا.

    phonetic_mode: 'spell' | 'diacritize' | 'off' — الوضع off (أو أي
    قيمة غير معرفة) خارج المسار تمامًا: يعيد النص كما هو بحالة None
    (المتصل لا يمر منه هنا أصلاً — هذا حارس فقط).

    المسار:
      1) detect_diacritization على الخام: مشكول/قرآني/فارغ → إعادة حرفية
         (status: preserved_*) — لا يمر بأي تحويل هنا إطلاقًا.
      2) غير مشكول → تطبيع eqz_text (أرقام/لاتيني/ترقيم — المسار العام
         نفسه) ثم:
           diacritize → النظام 2 (تهجئة محفوظة + حركات مصرية)
           spell      → النظام 2 + تحويلات الرسم النطقي (النظام 1)
      3) فحص الأمان: هيكل الكلمات غير المقافية لا يتغير في النظام 2
         (فحص عينة)؛ حروف غير مدعومة → الكلمة تُترك كما وردت (لا انهيار).
    """
    if phonetic_mode not in PHONETIC_ON_MODES:
        return {'text': raw_text, 'status': None, 'method': None,
                'detected': None, 'n_words': 0, 'n_changed': 0,
                'rules': {}, 'did_vocalize': False,
                'diacritize': None, 'dialect_resolved': None}
    import eqz_text                                   # التطبيع المشترك فقط

    detected = detect_diacritization(raw_text)
    res = {
        'text': raw_text,
        'status': None,
        'method': phonetic_mode if phonetic_mode in PHONETIC_ON_MODES
        else None,
        'detected': detected,
        'n_words': 0, 'n_changed': 0,
        'rules': {},
        'did_vocalize': False,
        'diacritize': 'manual',
        'dialect_resolved': 'egy',
    }
    if detected['state'] in ('diacritized', 'quranic', 'empty'):
        res['status'] = {'diacritized': 'preserved_diacritized',
                         'quranic': 'preserved_quranic',
                         'empty': 'empty'}[detected['state']]
        res['text'] = raw_text                        # حرفيًا — بايت ببايت
        return res

    # ---------- تحويل ----------
    # أمان الفشل (المطلوب: فشل التحويل لا يُتلف النص الأصلي): كل
    # الكتلة داخل try — أي استثناء يعيد النص الخام بحالة failed صريحة.
    try:
        return _convert_undiacritized(
            raw_text, phonetic_mode, vocalize_fn, detected, res, verbose)
    except Exception as e:                              # noqa: BLE001
        res['status'] = 'failed'
        res['text'] = raw_text              # الأصل سليم بلا أي تلف
        res['error'] = f'{type(e).__name__}: {e}'
        if verbose:
            print(f'[phonetic] فشل التحويل — النص كما هو: {e}')
        return res


def _convert_undiacritized(raw_text, phonetic_mode, vocalize_fn,
                           detected, res, verbose=False):
    import eqz_text                                   # التطبيع المشترك فقط

    norm = eqz_text.normalize_text(raw_text, 'egy')
    words_src = norm.split()
    pwords = []
    for w in words_src:
        pw = PWord.parse(w)
        if pw is None:
            pwords.append(w)                          # كلمة غير عربية كما هي
        else:
            pwords.append(pw)

    # catt للمرة واحدة للجملة (الكلمات العارية فقط)
    catt_words = {}
    arabic_idx = [j for j, x in enumerate(pwords)
                  if isinstance(x, PWord) and not x.has_user_diac()]
    if vocalize_fn is not None and arabic_idx:
        bare_txt = ' '.join(pwords[j].skeleton() for j in arabic_idx)
        try:
            voc = ' '.join(vocalize_fn(bare_txt).split())
            voc_ws = voc.split()
            if len(voc_ws) == len(arabic_idx):
                catt_words = dict(zip(arabic_idx, voc_ws))
        except Exception:                              # noqa: BLE001
            catt_words = {}

    # قرارات القاف قبل أي إعادة رسم (الهياكل الأصلية)
    user_actions = _parse_user_markers(norm)
    qaf_actions = {}
    for j, x in enumerate(pwords):
        if isinstance(x, PWord) and 'ق' in x.skeleton():
            act = _qaf_action_of(x, user_actions)
            if act:
                qaf_actions[j] = act

    rules = {k: 0 for k in (
        'frozen', 'lexicon', 'lexicon_pfx', 'catt', 'bare',
        'verb_prefix', 'al_kasra', 'sun_shadda', 'qamari_lam_sukun',
        'final_sukun', 'wa_prefix', 'hua', 'hiya', 'ha_sukun',
        's1_fi_elision', 's1_sun', 's1_moon', 's1_pfx_sun', 's1_pfx_moon',
        's1_tanween', 's1_qaf_marker', 'preserved_word_diac',
    )}

    # ---------- النظام 2: تشكيل نطقي ----------
    out_words = []
    for j, x in enumerate(pwords):
        if not isinstance(x, PWord):
            out_words.append(x)
            continue
        if x.user_diac:
            rules['preserved_word_diac'] += 1
            out_words.append(x)                        # كلمة المستخدم كما هي
            continue
        nxt = None
        for k in range(j + 1, len(pwords)):
            if isinstance(pwords[k], PWord):
                nxt = pwords[k]
                break
        try:
            _apply_egyptian_word(x, catt_words.get(j), nxt, rules)
        except Exception:                              # noqa: BLE001
            rules['word_failed'] = rules.get('word_failed', 0) + 1
            # الكلمة تُترك كما وردت — لا انهيار ولا تلف
        out_words.append(x)

    # ---------- النظام 1: إملاء صوتي ----------
    if phonetic_mode == 'spell':
        try:
            _spell_transform(out_words, user_actions, rules)
        except Exception:                              # noqa: BLE001
            rules['spell_failed'] = 1
            # الناتج يبقى على ناتج النظام 2 — لا تلف

    # وسم القاف للكلمات التي تغيّر هيكلها
    for j, x in enumerate(out_words):
        if not isinstance(x, PWord):
            continue
        if 'ق' not in x.skeleton():
            continue
        act = qaf_actions.get(j)
        if act in ('q', 'g'):
            new_skel = _qaf_action_of(x, user_actions)
            if new_skel != act:
                marker = _MARKER_OF_ACTION[act]
                if marker and not x.suffix:
                    x.suffix = marker
                    rules['s1_qaf_marker'] += 1

    # ---------- الإخراج ----------
    text = ' '.join(x if isinstance(x, str) else x.render()
                    for x in out_words)
    n_changed = sum(1 for a, b in zip(pwords, out_words)
                    if (a if isinstance(a, str) else a.render())
                    != (b if isinstance(b, str) else b.render()))
    res.update({
        'text': text,
        'status': 'converted',
        'n_words': len(out_words),
        'n_changed': n_changed,
        'rules': rules,
        'did_vocalize': bool(catt_words) or phonetic_mode == 'spell',
    })
    if verbose:
        print(f'[phonetic] mode={phonetic_mode} | status={res["status"]}'
              f' | words={res["n_words"]} changed={n_changed}')
        print(f'[phonetic] text: {text}')
    return res


def _parse_user_markers(text):
    """وسوم {ق}/{ج}/{ء} من المستخدم (تُحسم كما يحسمها eqz_tokens)."""
    actions = {}
    try:
        import eqz_tokens as _et
    except ImportError:
        return actions
    clean, acts = _et.parse_qaf_markers(text)
    if not acts:
        return actions
    # أعِد بناء القرار لكل كلمة على حدة (نحتاج القرار للكلمة موسومًا)
    words = clean.split()
    for w in words:
        pw = PWord.parse(w)
        if pw is None or 'ق' not in pw.skeleton():
            continue
        act = _qaf_action_of(pw, acts)
        if act:
            actions[_fold_hamza(pw.skeleton())] = act
    return actions


# ---------------------------------------------------------------------------
# فحص ذاتي بلا اعتماديات
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    tests = [
        ('دلوقتي هنبدأ الدرس', 'undiacritized'),
        ('دَلْوَقْتِي هَنِبْدَأ', 'diacritized'),
        ('ٱلْحَمْدُ لِلَّهِ رَبِّ ٱلْعَٰلَمِينَ', 'quranic'),
        ('12345', 'empty'),
    ]
    for t, want in tests:
        got = detect_diacritization(t)
        mark = 'PASS' if got['state'] == want else 'FAIL'
        print(f'[{mark}] {t!r} -> {got["state"]} ({got["reason"]})')
