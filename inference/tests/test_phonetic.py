#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""اختبار النطق المصري الصوتي — الخيار المستقل (eqz_phonetic)
=============================================================================
يغطي نقاط مواصفة المهمة §13 (اختبارات الانحدار والعزل) على مستوى المحول
والمسار الموحد (infer.prepare_text_rich) — التكامل الكامل (خادم حقيقي +
بث) في test_phonetic_server.py.

الأقسام:
  أ) كشف حالة النص: غير مشكول / مشكول كامل / جزئي / حركات متفرقة /
     قرآني / فارغ — تفسير «مشكول» عملي قابل للاختبار.
  ب) الحفظ الحرفي: النص المشكول/القرآني يُعاد بايت-بايت من المحول،
     وعبر المسار الكامل لا تتغير همزاته/ألفاته/تاؤه المربوطة/مسافاته.
  ج) التحويل — النظام 2 (تشكيل نطقي): أشكال corpus (يِتْكَلِّمْ ·
     بِيِبْعَت)، اِلْ + شدة شمسية، وِ، سلامة الهيكل الحرفي.
  د) التحويل — النظام 1 (إملاء صوتي): إدغام ال (إِنَّمُوذَج)، حذف
     اتصال فِي+ال (فِلْآخِر)، تنوين → نون (فورَنْ)، التضعيف شدةً لا
     حرفين، حفظ قرار القاف بوسم {ق}/{ج} عند تغير الهيكل.
  هـ) عزل الأوضاع القائمة: egyptian/fusha/manual/auto تعطي نفس
     مخرجاتها المجمّدة قبل الإضافة (لا سلوك جديد في مسارها).
  و) العزل السلوكي: لا تحويل مزدوج (idempotent)، لا تسرب إعدادات،
     تبديل الوضع وإعادته، فشل التحويل لا يُتلف الأصل، النصوص
     المختلطة (أرقام/لاتيني/رموز غريبة) لا تكسر المسار.
  ز) صحة الفونيمات: الأشكال الذهبية تعطي متتاليات الفونيم المصري
     المقيسة عبر G2P (إثبات أن الرسم الجديد منطوق كما قُصد).

تشغيل:  python3 tests/test_phonetic.py   (من مجلد inference/)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
INF_DIR = os.path.dirname(HERE)
LIB_DIR = os.path.join(INF_DIR, 'lib')
for p in (INF_DIR, LIB_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import eqz_phonetic as ep                       # noqa: E402
import eqz_text                                 # noqa: E402
import infer                                     # noqa: E402
from tts_arabic.text import (                   # noqa: E402
    arabic_to_buckwalter, buckwalter_to_phonemes)

try:
    import eqz_tokens                            # noqa: E402
    _TOKS = eqz_tokens.get_tokenizers([LIB_DIR])
except Exception:                                # noqa: BLE001
    _TOKS = None

results = []


def check(case_id, ok, msg=''):
    results.append({'case': case_id, 'ok': bool(ok), 'msg': msg})
    print(('[PASS] ' if ok else '[FAIL] ') + case_id +
          ('' if ok else f'  <<< {msg}'))


BASE = ('النموذج اللغوي بيبعت النص على دفعات، والمحرك لازم يتكلم فورًا '
        'من أول دفعة، والصوت لازم يفضل شغال بدون انتظار، والمقاطعة لازم '
        'توقف كل حاجة في نفس اللحظة، وفي الآخر نقيس كل الأزمنة ونقارن النسخ.')

# خطوط الأساس المجمّدة (مخرجات الأوضاع القائمة قبل إضافة الخيار —
# توليد فعلي بالمسار الحي بتاريخ 2026-10-11 قبل أي تغيير سلوكي)
# خطوط الأساس المجمّدة — ملتقطة برمجيًا من المسار الفعلي (prepare_text_rich) بتاريخ 2026-10-11؛
# المقارنة كانونية (canon) لاختلاف رسم ترتيب الحركات غير المرئي.
FROZEN_BASE = {
    'egyptian': 'اِلنَّمُوذَجْ اِللُّغَوِيّ بِيَبِعْتْ اِلنَّصّ عَلَى دُفَعَاتْ, وِالْمُحَرِّكْ لَازِمْ يَتَكَلَّمْ فَوْرَاً مِنْ أَوَّلْ دَفْعَة',
    'fusha': 'النَّمُوذَجُ اللُّغَوِيِّ بِيَبِعْتُ النَّصَّ عَلَى دُفَعَاتٍ, وَالْمُحَرِّكُ لَازِمٌ يَتَكَلَّمُ فَوْرًا مِنْ أَوَّلِ دَفْعَةٍ',
    'manual': 'النموذج اللغوي بيبعت النص على دفعات, والمحرك لازم يتكلم فورًا من أول دفعة',
    'auto_msa': 'سَوْفَ يَتِمُّ إنْشَاءُ التَّقْرِيرِ الَّذِي طَلَبَتْهُ',
}
BASE_SHORT = 'النموذج اللغوي بيبعت النص على دفعات، والمحرك لازم يتكلم فورًا من أول دفعة'

CATT = infer.catt_vocalize

AR_LET = lambda c: '\u0621' <= c <= '\u064A' and c != '\u0640'
DIAC = lambda c: '\u064B' <= c <= '\u0652'


def canon(s):
    """ترتيب كانوني (شدة قبل الحركة) — المسار يعطيه دائمًا لكن المقارنات
    النصية يجب ألا تتأثر برسم الحركات المرئي المتطابق."""
    import re
    return re.sub('([\u064B-\u0650])(\u0651)', r'\2\1', s)


def norm_phones(ph):
    """توحيد الفونيمات للمقارنة: بلا حالة كبيرة/أرقام سياق."""
    return [p.lower().rstrip('0123456789') for p in ph]


def skel(text):
    return ''.join(c for c in text if AR_LET(c))


def strip_d(text):
    return ''.join(c for c in text if not DIAC(c))


# ═══════════════════════════════════════════════════ أ) كشف حالة النص ═══
print('\n── أ) كشف حالة النص ────────────────────────────────────')
D = ep.detect_diacritization
check('A1_undiacritized', D('دلوقتي هنبدأ الدرس')['state'] == 'undiacritized')
check('A2_full_diacritized',
      D('دَلْوَقْتِي هَنِبْدَأ اِلدَّرْس')['state'] == 'diacritized')
check('A3_partial_diacritized',
      D('دَلْوَقْتِي هنبدأ الدرس')['state'] == 'diacritized',
      'كثافة جزئية ≥ 0.30 تُحفظ')
check('A4_sparse_marks',
      D('اللي نَعرفه هنبدأ الدرس')['state'] == 'undiacritized',
      'حركات متفرقة لأغراض إزالة الالتباس لا تمنع التحويل')
check('A4b_dagger_alef_is_quranic',
      D('هٰذا الرحمٰن')['state'] == 'quranic',
      'الألف الخنجرية علامة مركبة — حفظ حرفي (موثق)')
check('A5_quranic',
      D('ٱلْحَمْدُ لِلَّهِ رَبِّ ٱلْعَٰلَمِينَ')['state'] == 'quranic')
check('A6_quranic_small_marks',
      D('قُرْآنًا فَرَقْنَاهُ مُفَصَّلًا ۞')['state'] == 'quranic')
check('A7_empty', D('12345 hello')['state'] == 'empty')
check('A8_threshold_boundary',
      D('كَذَا هُوَ نَصٌّ مُشَكَّلٌ كِفَايَةً لِلْقِرَاءَةِ أَيُّهَا اَلْقَارِئ'
        )['state'] == 'diacritized')

# ══════════════════════════════════════════════ ب) الحفظ الحرفي ═════════
print('\n── ب) الحفظ الحرفي ──────────────────────────────────────')
DIAC_TXT = ('اَلنَّمُوذَجُ اَللُّغَوِيُّ يُبْعِثُ اَلنَّصَّ عَلَى دُفَعَاتٍ '
            'وَيَتَكَلَّمُ فَوْرًا')
for mode in ('spell', 'diacritize'):
    r = ep.prepare_phonetic(DIAC_TXT, mode, vocalize_fn=CATT)
    check(f'B1_preserved_bytes_{mode}',
          r['text'] == DIAC_TXT and r['status'] == 'preserved_diacritized',
          f'status={r["status"]}')

QR_TXT = 'إِنَّ ٱللَّهَ يَأْمُرُ بِٱلْعَدْلِ وَٱلْإِحْسَٰنِ'
for mode in ('spell', 'diacritize'):
    r = ep.prepare_phonetic(QR_TXT, mode, vocalize_fn=CATT)
    check(f'B2_quranic_preserved_{mode}',
          r['text'] == QR_TXT and r['status'] == 'preserved_quranic')

# عبر المسار الكامل: الهمزات/الألفات/التاء المربوطة/المسافات لا تتغير
HAMZA_TXT = 'هَذَا مُؤَامَرَةٌ عَلَى إِبْطَالِ الْأَنْوَاءِ أَسْأَلُ اللهَ'
r = infer.prepare_text_rich(HAMZA_TXT, 'auto', 'egy', phonetic_mode='spell')
check('B3_hamza_forms_preserved',
      strip_d(r['text']) == strip_d(HAMZA_TXT),
      f'{strip_d(r["text"])} != {strip_d(HAMZA_TXT)}')
check('B3b_status_preserved', r.get('phonetic_status') == 'preserved_diacritized')

# كلمة المستخدم المشكولة داخل نص عارٍ تُحفظ كما هي
r = ep.prepare_phonetic('هنبدأ اَلدَّرْسَ بكرة', 'diacritize',
                        vocalize_fn=CATT)
check('B4_user_diac_word_kept', 'اَلدَّرْسَ' in r['text'],
      r['text'])

# ═══════════════════════════════════ ج) النظام 2: تشكيل نطقي ═══════════
print('\n── ج) النظام 2: التشكيل النطقي ───────────────────────────')
r2 = ep.prepare_phonetic(BASE, 'diacritize', vocalize_fn=CATT)
t2 = r2['text']
check('C1_status_converted', r2['status'] == 'converted')
# أشكال corpus المصرية (القيمة المضافة على الوضع المصري القائم)
check('C2_yitkallim', 'يِتْكَلِّمْ' in t2, t2)
check('C3_biyibat', 'بِيِبْعَت' in t2, t2)
# ال التعريف: كسرة + شدة شمسية + سكون قمرية
check('C4_il_kasra', canon('اِلنَّ') in canon(t2), t2)
check('C5_sun_shadda', canon('اِللَّحْظَة') in canon(t2), t2)
check('C6_qamari', 'اِلْمُقَاطَعَة' in t2 or 'وِاِلْمُقَاطَعَة' in t2
      or 'وِالْمُقَاطَعَة' in t2, t2)
# سلامة الهيكل الحرفي الكاملة (لا حرف يُحذف ولا يضاف ولا يستبدل)
check('C7_skeleton_intact', skel(t2) == skel(BASE),
      f'{skel(t2)} != {skel(BASE)}')
# لا تنوين إعرابي خارج أشكال المعجم (دُفْعَاتٍ catt → دُفْعَاتْ)
check('C8_no_i3rab_tanween', 'دُفْعَاتْ' in t2 and 'دُفْعَاتٍ' not in t2, t2)
# عبر المسار الموحد: نفس النص يصل النموذج
r_full = infer.prepare_text_rich(BASE, 'auto', 'egy',
                                 phonetic_mode='diacritize')
check('C9_rich_path_same_text', r_full['text'] == t2)
check('C10_rich_diac_manual', r_full['diacritize'] == 'manual')
check('C11_rich_dialect_egy', r_full['dialect_resolved'] == 'egy')

# ═══════════════════════════════════ د) النظام 1: إملاء صوتي ═══════════
print('\n── د) النظام 1: الإملاء الصوتي ───────────────────────────')
r1 = ep.prepare_phonetic(BASE, 'spell', vocalize_fn=CATT)
t1 = r1['text']
check('D1_status_converted', r1['status'] == 'converted')
# إدغام ال الشمسية كتابةً: النموذج → إِنَّمُوذَج (لام تسقط، شدة على ن)
check('D1_article_sun', canon('إِنَّمُوذَج') in canon(t1), t1)
check('D2_article_moon', 'إِلْمُحَرِّكْ' in t1 or 'إِلْأَزْمِنَة' in t1, t1)
# حذف الاتصال: وفي + الآخر → وِفِلْآخِر (قاعدة Wikipedia الموثقة)
check('D3_fi_elision', canon('وِفِلْآخَر') in canon(t1), t1)
# تنوين الفتح → نون مرسومة (فورًا → فورَنْ)
check('D4_tanween_nun', 'فورَنْ' in t1, t1)
# التضعيف شدةً لا حرفين متتاليين بلا شدة (وِصُّوت لا وِصْصُوت)
r_w = ep.prepare_phonetic('والصوت لازم يفضل', 'spell', vocalize_fn=CATT)
check('D5_gemination_shadda', canon('وِصَّوْت') in canon(r_w['text']), r_w['text'])
# عبر المسار الموحد
r_full1 = infer.prepare_text_rich(BASE, 'auto', 'egy', phonetic_mode='spell')
check('D6_rich_path', r_full1['text'] == t1)
check('D7_phonetic_fields', r_full1.get('phonetic') == 'spell'
      and r_full1.get('phonetic_status') == 'converted')

# ═════════════════════════ هـ) عزل الأوضاع القائمة ════════════════════
print('\n── هـ) عزل الأوضاع القائمة (انحدار مجمّد) ────────────────')
for mode_name, expected in (('egyptian', FROZEN_BASE['egyptian']),
                            ('fusha', FROZEN_BASE['fusha']),
                            ('manual', FROZEN_BASE['manual'])):
    got = infer.prepare_text_rich(BASE_SHORT, mode_name, 'egy')['text']
    check(f'E1_{mode_name}_unchanged', canon(got) == canon(expected),
          f'{got} != {expected}')
got_auto_msa = infer.prepare_text_rich(
    'سوف يتم إنشاء التقرير الذي طلبته', 'auto', 'auto')['text']
check('E2_auto_msa_unchanged',
      canon(got_auto_msa) == canon(FROZEN_BASE['auto_msa']),
      got_auto_msa)
# الوضع المصري بعد تشغيل صوتي سابق في نفس العملية (لا تسرب حالة)
_ = infer.prepare_text_rich(BASE_SHORT, 'auto', 'egy', phonetic_mode='spell')
got2 = infer.prepare_text_rich(BASE_SHORT, 'egyptian', 'egy')['text']
check('E3_no_state_leak', canon(got2) == canon(FROZEN_BASE['egyptian']), got2)
# det_tashkeel لم يُستدعَ في المسار الصوتي (عزل القواعد القديمة)
_used = {'hit': False}
import det_tashkeel as _dt                                # noqa: E402
_orig_process = _dt.get_default().process


def _spy(*a, **k):
    _used['hit'] = True
    return _orig_process(*a, **k)


_dt.get_default().process = _spy
_ = infer.prepare_text_rich(BASE_SHORT, 'auto', 'egy',
                            phonetic_mode='diacritize')
_dt.get_default().process = _orig_process
check('E4_det_not_in_phonetic_path', not _used['hit'],
      'قواعد det القديمة أعادت معالجة مخرجات المحول الجديد!')

# ═════════════════════════════ و) العزل السلوكي ════════════════════════
print('\n── و) العزل السلوكي ──────────────────────────────────────')
# لا تحويل مزدوج: ناتج التحويل مشكول كامل → إعادة المرور تحفظه
r_again = ep.prepare_phonetic(r1['text'], 'spell', vocalize_fn=CATT)
check('F1_no_double_convert',
      r_again['status'] == 'preserved_diacritized'
      and r_again['text'] == r1['text'])
# النظامان مستقلان: اختيار spell لا يغير سلوك diacritize
r_d = ep.prepare_phonetic(BASE, 'diacritize', vocalize_fn=CATT)
r_d2 = ep.prepare_phonetic(BASE, 'diacritize', vocalize_fn=CATT)
check('F2_methods_independent', r_d['text'] == r_d2['text'])
check('F3_spell_differs_from_diacritize', r1['text'] != r_d['text'])
# تبديل الوضع مرارًا (جلسة واحدة) يعيد نفس النتائج
seq = [ep.prepare_phonetic(BASE, m, vocalize_fn=CATT)
       for m in ('diacritize', 'spell', 'diacritize', 'off', 'diacritize')]
check('F4_toggle_stable',
      seq[0]['text'] == seq[2]['text'] == seq[4]['text']
      and seq[1]['text'] == ep.prepare_phonetic(BASE, 'spell',
                                                vocalize_fn=CATT)['text'])
check('F5_off_is_passthrough', seq[3]['status'] is None,
      f"off يجب أن يكون خارج المسار الصوتي: {seq[3]['status']}")
# فشل التحويل لا يُتلف الأصل
_orig_conv = ep._convert_undiacritized


def _boom(*a, **k):
    raise RuntimeError('محاكاة فشل')


ep._convert_undiacritized = _boom
r_fail = ep.prepare_phonetic('النموذج بيبعت النص', 'spell')
ep._convert_undiacritized = _orig_conv
check('F6_failure_keeps_original',
      r_fail['status'] == 'failed' and r_fail['text'] == 'النموذج بيبعت النص')
# نصوص مختلطة: أرقام/لاتيني/رموز
r_mix = ep.prepare_phonetic('عندي 5 كتب و meeting بكرة (#مهم!)',
                            'diacritize', vocalize_fn=CATT)
check('F7_mixed_text_no_crash', r_mix['status'] == 'converted'
      and 'خَمْسَة' in r_mix['text'] or 'خمسة' in r_mix['text'],
      r_mix['text'])
r_weird = ep.prepare_phonetic('النص … «مُقاطَعة» — 20% غريب ^_^',
                             'spell', vocalize_fn=CATT)
check('F8_weird_chars_no_crash', isinstance(r_weird['text'], str)
      and len(r_weird['text']) > 0)
# علامات قاف المستخدم تنجو عبر المسار الصوتي
r_mk = ep.prepare_phonetic('قطعة{ق} قماش على رقم{ج} وقال{ء} شكرًا',
                           'diacritize', vocalize_fn=CATT)
check('F9_user_qaf_markers_kept',
      '{ق}' in r_mk['text'] and '{ج}' in r_mk['text'] and '{ء}' in r_mk['text'],
      r_mk['text'])
# النظام 1: كلمة قاف بقرار مدرب تُوسم إذا تغير هيكلها (القانون)
r_q = ep.prepare_phonetic('القانون واضح', 'spell', vocalize_fn=CATT)
check('F10_qaf_marker_attached',
      '{ق}' in r_q['text'] or 'قانون{ق}' in r_q['text'], r_q['text'])

# ═════════════════════════ ز) صحة الفونيمات (G2P) ═════════════════════
print('\n── ز) صحة الفونيمات عبر G2P ──────────────────────────────')
GOLDEN_PHONES = [
    # (الشكل الذهبي، الفونيم المتوقع (قابل للاختبار بالاحتواء))
    ('إِنَّصّ', ['<', 'i', 'nn', 'a', 'ss']),        # in-naSS
    ('وِفِلْآخِرْ', ['w', 'i', 'f', 'i', 'l', '<', 'aa', 'x']),  # wifil-ʔāxer
    ('فَوْرَنْ', ['f', 'a', 'w', 'r', 'a', 'n']),     # fawran
    ('وِصَّوْت', ['w', 'i', 'ss', 'a']),             # wiSSawt (شكل معجم corpus)
    ('يِتْكَلِّمْ', ['y', 'i', 't', 'k', 'a', 'll', 'i']),  # yitkallim
    ('إِنَّمُوذَجْ', ['<', 'i', 'nn', 'a', 'm', 'uu']),  # innamūdaj
]
for form, want in GOLDEN_PHONES:
    ph = norm_phones(
        buckwalter_to_phonemes(arabic_to_buckwalter(form)).split())
    ok = all(w in ph for w in want)
    check(f'G1_phonemes[{form}]', ok, f'ph={ph} want~{want}')

if _TOKS:
    toks_ms, toks_egy, _, _ = _TOKS
    # وِصَّوْت عبر toks_egy: قاف؟ لا قاف هنا — شدة تتحول _dbl_
    tk = toks_egy('وِصَّوْت')
    check('G2_shadda_dbl_token', 'S' in tk and '_dbl_' in tk, str(tk))
    # إِنَّصّ عبر toks_egy (تضعيف نهائي بشدة)
    tk2 = toks_egy('إِنَّصّ')
    check('G3_final_geminate', 'S' in tk2 and '_dbl_' in tk2, str(tk2))
    # لا بيغرام (S,S) بلا شدة في ناتج النظام 1 كاملًا (ضمان داخل التوزيع)
    r_s1 = ep.prepare_phonetic(BASE, 'spell', vocalize_fn=CATT)
    tk_all = toks_egy(r_s1['text'])
    bare_pairs = sum(1 for a, b in zip(tk_all, tk_all[1:])
                     if a == b and a not in ('_dbl_',))
    check('G4_no_bare_geminate_pairs', bare_pairs == 0,
          f'{bare_pairs} زوج حرفين متطابقين بلا شدة')

# ═════════════════════════════════════════════════════ التقرير ═════════
n_ok = sum(1 for r in results if r['ok'])
print('\n' + '=' * 70)
print(f'النتيجة: {n_ok} PASS / {len(results) - n_ok} FAIL')
out = os.path.join(HERE, 'phonetic_results.json')
with open(out, 'w', encoding='utf-8') as f:
    json.dump({'n_pass': n_ok, 'n_fail': len(results) - n_ok,
               'results': results}, f, ensure_ascii=False, indent=1)
print(f'التقرير: {out}')
sys.exit(0 if n_ok == len(results) else 1)
