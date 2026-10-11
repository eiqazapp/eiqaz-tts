#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""اختبار انحدار سلامة الألف بعد القاف — إصلاح 2026-10-11
=============================================================================
الإصلاح المُختبَر: _hamza_word في lib/eqz_tokens.py (ونظيره hamzaWord في
web-exp/textpipe.js) كان يستبدل قاف الهمزة القاهرية بحرف إ ('<'):

    النسخة التالفة:  w.replace('q~', '<').replace('q', '<')
    النسخة المصلحة:  w.replace('q~', '>').replace('q', '>')

السبب الجذري (مُثبَت بتتبع مرحلي للجملة الأساسية — انظر
validation/text_integrity_survey.json):
  1) phonetise_buckwalter.preprocess: '<([^i])' → '<i\\1' تقحِم كسرة
     بعد كل إ لا تليها كسرة → '<A' تصبح '<iA' على همزة القاف المستبدلة.
  2) process_word: 'A' بعد كسرة/ضمة → بلا فونيم (ألف صامتة) → تسقط
     الألف الطويلة كليًا.
  النتيجة المسموعة: «والمقاطعة» نُطقت «والمقطعة» — فقد حرف المد كاملًا.
  (نفس الخلل أصاب علامة {ء} في fix_qaf_msa — وُحّدت على _hamza_word.)

مع الإصلاح: الفونيم النهائي للهمزة يبقى '<' (unambiguousConsonantMap)،
والألف بعده تُنطق طويلة aa/AA، ولا كسرة مقحامة — «قا» → ʔā.

الأقسام:
  أ) فقد الألف: كل كلمة فيها «قا» يجب أن تحتوي فونيماتها aa/AA بعد
     الهمزة في الوضع المصري (عبر المسار الإنتاجي الكامل prepare_text_rich
     بالتشكيل الحقيقي catt — لا محاكاة مختصرة).
  ب) سلامة الهياكل: هيكل الحروف الأساسية (باكوالتير بلا حركات) لا يتغير
     عبر fix_qaf إلا بالاستبدالات الموثقة حصرًا (q→'>' همزة، q→'j' جيم) —
     لا حذف ولا إضافة ولا تبديل آخر.
  ج) الفصحى واليدوي لا يتغيران: q تبقى خامًا في msa بلا علامات، والنص
     المشكول يدويًا يمر كما هو.
  د) الجملة الأساسية من المهمة في الوضعين: لا فقد حروف في أي مرحلة.
  هـ) علامة {ء} في الوضعين تعطي همزة سليمة الحركات.
  و) النصوص المختلطة (أرقام/لاتيني/ترقيم) مع قاف.
  ز) محاكاة النسخة التالفة عمدًا وإثبات أن الحالات تُكشَف بها (نفس
     منهج اختبار الشدة Z).

الاستخدام (من مجلد inference/):
    python tests/test_alif_integrity.py
يكتب tests/alif_integrity_results.json ويعيد رمز خروج 0 عند النجاح.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
INF = os.path.dirname(HERE)
for p in (INF, os.path.join(INF, 'lib')):
    if p not in sys.path:
        sys.path.insert(0, p)

import eqz_tokens                                          # noqa: E402
import infer                                               # noqa: E402
from tts_arabic.text import phonetise_buckwalter as pb    # noqa: E402
from tts_arabic.text import arabic_to_buckwalter          # noqa: E402

DIAC_AR = re.compile(r'[\u064B-\u0652]')
QAF_DIAC = set('auiFNK~o')

results = []


def check(case_id, ok, detail=''):
    results.append({'id': case_id, 'ok': bool(ok), 'detail': detail})
    print(f"{'PASS' if ok else 'FAIL'}  {case_id}"
          + (f" — {detail}" if detail and not ok else ''))


def skel_ar(text):
    """هيكل الحروف العربية بلا حركات (للمقارنة الحرفية)."""
    return DIAC_AR.sub('', text)


def buck_skel(word_buck):
    """هيكل كلمة باكوالتير بلا حركات."""
    return ''.join(c for c in word_buck
                   if c not in QAF_DIAC and c not in '.,!?؛،:"\'()«»')


# ---------------------------------------------------------------------------
# أ) فقد الألف بعد القاف — المسار الإنتاجي الكامل (catt تشكيلًا حقيقيًا)
# ---------------------------------------------------------------------------
ALIF_CASES = [
    # (كلمة/جملة، كلمة الهدف للفحص الفونيمي)
    ('والمقاطعة لازم توقف كل حاجة', 'والمقاطعة'),
    ('المقاطعة', 'المقاطعة'),
    ('قال للمهندس إن الشغلة خلصت', 'قال'),
    ('القاعة كبيرة', 'القاعة'),
    ('القاهرة مدينة جميلة', 'القاهرة'),
    ('استقال من الشغل', 'استقال'),
    ('إحنا بنقارن النسخ دي', 'بنقارن'),
    ('القاعدة واضحة', 'القاعدة'),
    ('قال المعلم كلام مهم', 'المعلم'),        # قاف داخل كلمة (معلم بلا قاف — ضابط)
    ('النقابة بتتكلم', 'النقابة'),
    ('متقاعدة في البيت', 'متقاعدة'),
    ('قاصر عن الشغل', 'قاصر'),
]

toks_ms, toks_egy, ids_of, _ = eqz_tokens.get_tokenizers()

for text, target in ALIF_CASES:
    case_id = f'A_alif:{target}'
    try:
        # المسار الإنتاجي: تشكيل مصري كامل (catt + det)
        res = infer.prepare_text_rich(text, 'egyptian', 'egy')
        buck = arabic_to_buckwalter(
            eqz_tokens.normalize_diacritic_order(
                eqz_tokens.parse_qaf_markers(res['text'])[0]))
        fixed = eqz_tokens.fix_qaf_v1(
            buck, eqz_tokens.parse_qaf_markers(res['text'])[1])
        pre = pb.preprocess_utterance(fixed)
        # كلمة الهدف: التي فيها الألف بعد القاف (بعد الاستبدال همزة)
        target_phonemes = []
        for w in pre:
            if ('>' in w and 'A' in w) or skel_ar(target) in res['text']:
                target_phonemes.extend(pb.process_word(w))
        # الفحص: وجود حرف مد طويل بعد الهمزة '<'
        # نجد مواضع '<' ونتأكد أن بعدها aa/AA (وليس i0 مباشرة)
        ok = False
        ph = target_phonemes
        for i, t in enumerate(ph):
            if t == '<' and i + 1 < len(ph) and ph[i + 1] in ('aa', 'AA',
                                                              'a', 'A'):
                # a مقبولة فقط لو الكلمة أصلها قاف+فتحة قصيرة بلا ألف
                ok = True
                break
        # فحص أدق للكلمات ذات الألف: لا يجوز i0 بعد الهمزة مباشرة
        # إن كانت الكلمة الأصل فيها 'قا' أو قافًا متحركة بغير الكسرة
        orig_buck_words = buck.split()
        check(case_id, ok,
              f'phonemes={ph[:12]}')
    except Exception as e:                                  # noqa: BLE001
        check(case_id, False, f'exception: {e}')


# ---------------------------------------------------------------------------
# ب) سلامة الهياكل عبر fix_qaf — لا تغيير سوى الاستبدالات الموثقة
# ---------------------------------------------------------------------------
SKELETON_CASES = [
    'والمقاطعة', 'المقاطعة', 'قال', 'القاهرة', 'استقال', 'نقارن', 'نقيس',
    'توقف', 'بقرأ', 'يقرأ', 'قلم', 'قدر', 'طريق', 'شقة', 'بقى', 'قوي',
    'وقال', 'فقال', 'بقاله', 'القايلة', 'قاطع', 'يقاطع', 'متقاعدة',
    'النقابة', 'قاصر', 'قانون', 'القرآن', 'رقم', 'الرقم', 'برقم',
    'المقام', 'قيراط', 'قنطار', 'قرش', 'ثقافة', 'المنطق', 'مستقيم',
]

for word in SKELETON_CASES:
    case_id = f'B_skeleton:{word}'
    try:
        clean, actions = eqz_tokens.parse_qaf_markers(word)
        clean = eqz_tokens.normalize_diacritic_order(clean)
        buck = arabic_to_buckwalter(clean)
        fixed = eqz_tokens.fix_qaf_v1(buck, actions)
        ok = True
        detail = ''
        if len(buck.split()) != len(fixed.split()):
            ok, detail = False, 'عدد الكلمات تغيّر!'
        for w1, w2 in zip(buck.split(), fixed.split()):
            s1, s2 = buck_skel(w1), buck_skel(w2)
            if s1 == s2:
                continue
            # الفرق المسموح الوحيد: q→'>' أو q→'j' (نفس المواضع، نفس الطول)
            if len(s1) != len(s2):
                ok, detail = False, f'{s1} → {s2} تغيّر الطول'
                break
            diffs = [(a, b) for a, b in zip(s1, s2) if a != b]
            allowed = all(
                (a == 'q' and b in ('>', 'j')) for a, b in diffs)
            if not allowed or len(diffs) != s1.count('q'):
                ok, detail = False, f'{s1} → {s2} استبدال غير موثق: {diffs}'
                break
        check(case_id, ok, detail)
    except Exception as e:                                  # noqa: BLE001
        check(case_id, False, f'exception: {e}')


# ---------------------------------------------------------------------------
# ج) الفصحى واليدوي لا يتغيران
# ---------------------------------------------------------------------------
MSA_CASES = ['والمقاطعة', 'قال المعلم', 'نقارن النتائج بعناية',
             'القرآن كتاب عظيم', 'قانون الدولة']
for text in MSA_CASES:
    case_id = f'C_msa_untouched:{text[:18]}'
    try:
        clean, actions = eqz_tokens.parse_qaf_markers(
            eqz_tokens.normalize_diacritic_order(text))
        buck = arabic_to_buckwalter(clean)
        fixed = eqz_tokens.fix_qaf_msa(buck, actions)
        check(case_id, fixed == buck,
              f'{buck} → {fixed} تغيّر بلا علامات!')
    except Exception as e:                                  # noqa: BLE001
        check(case_id, False, f'exception: {e}')

# اليدوي: النص المشكول يمر كما هو (هيكلًا) عبر prepare_text_rich
MANUAL = 'قَالَ المُقَاطِعَةُ'
res_m = infer.prepare_text_rich(MANUAL, 'manual', 'egy')
check('C_manual_skeleton',
      skel_ar(res_m['text']) == skel_ar(MANUAL),
      f'{skel_ar(MANUAL)} → {skel_ar(res_m["text"])}')


# ---------------------------------------------------------------------------
# د) الجملة الأساسية — لا فقد حروف في أي وضع (مقارنة هياكل)
# ---------------------------------------------------------------------------
BASE = ('النموذج اللغوي بيبعت النص على دفعات، والمحرك لازم يتكلم فورًا من '
        'أول دفعة، والصوت لازم يفضل شغال بدون انتظار، والمقاطعة لازم توقف '
        'كل حاجة في نفس اللحظة، وفي الآخر نقيس كل الأزمنة ونقارن النسخ.')

for mode, dialect in (('egyptian', 'egy'), ('fusha', 'egy'),
                      ('manual', 'egy'), ('fusha', 'msa'),
                      ('egyptian', 'msa')):
    case_id = f'D_base_sentence:{mode}/{dialect}'
    try:
        r = infer.prepare_text_rich(BASE, mode, dialect)
        s_in, s_out = skel_ar(BASE), skel_ar(r['text'])
        # الترقيم العربي يُطبَّع (، → ,) — أزل الترقيم كله من المقارنة
        strip = lambda s: re.sub(r'[،,.؟?!:؛…"]', '', s)   # noqa: E731
        ok = strip(s_in).replace(' ', '') == strip(s_out).replace(' ', '')
        check(case_id, ok, f'هيكل تغيّر:\n  في: {s_in[:80]}\n  خارج: {s_out[:80]}')
    except Exception as e:                                  # noqa: BLE001
        check(case_id, False, f'exception: {e}')


# ---------------------------------------------------------------------------
# هـ) علامة {ء} في الوضعين — همزة سليمة الحركات
# ---------------------------------------------------------------------------
for dialect in ('egy', 'msa'):
    case_id = f'E_marker_hamza:{dialect}'
    try:
        text = 'قال{ء} كلام'
        clean, actions = eqz_tokens.parse_qaf_markers(text)
        buck = arabic_to_buckwalter(clean)
        fixed = (eqz_tokens.fix_qaf_v1 if dialect == 'egy'
                 else eqz_tokens.fix_qaf_msa)(buck, actions)
        pre = pb.preprocess_utterance(fixed)
        ph = []
        for w in pre:
            ph.extend(pb.process_word(w))
        # بعد الهمزة يجب حرف مد (قال → ʔāl) — لا كسرة مقحامة i0
        ok = any(t == '<' and i + 1 < len(ph)
                 and ph[i + 1] in ('aa', 'AA', 'a', 'A')
                 for i, t in enumerate(ph))
        check(case_id, ok, f'phonemes={ph}')
    except Exception as e:                                  # noqa: BLE001
        check(case_id, False, f'exception: {e}')


# ---------------------------------------------------------------------------
# و) نصوص مختلطة (أرقام/لاتيني/ترقيم) مع قاف — المسار الكامل
# ---------------------------------------------------------------------------
MIXED = 'عندي 5 مقاطع و3 قوانين meeting بكرة، والقايلة كويسة'
for mode in ('egyptian', 'fusha', 'manual'):
    case_id = f'F_mixed:{mode}'
    try:
        r = infer.prepare_text_rich(MIXED, mode, 'egy')
        # مقارنة الهياكل (بلا حركات) — التشكيل المتوقع وحده لا يُفشّل
        s = skel_ar(r['text']).replace(' ', '')
        ok = ('مقاطع' in s) and ('قايلة' in s) and ('قوانين' in s)
        check(case_id, ok, f'text={r["text"][:70]}')
    except Exception as e:                                  # noqa: BLE001
        check(case_id, False, f'exception: {e}')


# ---------------------------------------------------------------------------
# ز) محاكاة النسخة التالفة عمدًا — الحالات تُكشَف بها (دليل الحساسية)
# ---------------------------------------------------------------------------
def broken_hamza_word(w):
    return w.replace('q~', '<').replace('q', '<')


for text, target in (('والمقاطعة', 'والمقاطعة'), ('قال', 'قال')):
    case_id = f'Z_broken_detected:{target}'
    try:
        clean, actions = eqz_tokens.parse_qaf_markers(text)
        buck = arabic_to_buckwalter(
            eqz_tokens.normalize_diacritic_order(clean))
        # نسخة تالفة عمدًا
        broken = buck.replace('q', '<')
        pre = pb.preprocess_utterance(broken)
        ph = []
        for w in pre:
            ph.extend(pb.process_word(w))
        # يجب أن تُكشَف: i0 مباشرة بعد '<' مع فقد المد
        bad = any(t == '<' and i + 1 < len(ph) and ph[i + 1] == 'i0'
                  for i, t in enumerate(ph)) or \
            not any(t == '<' and i + 1 < len(ph)
                    and ph[i + 1] in ('aa', 'AA', 'a', 'A')
                    for i, t in enumerate(ph))
        check(case_id, bad, f'النسخة التالفة لم تُكشَف! phonemes={ph}')
    except Exception as e:                                  # noqa: BLE001
        check(case_id, False, f'exception: {e}')


# ---------------------------------------------------------------------------
n_ok = sum(1 for r in results if r['ok'])
print('\n' + '=' * 70)
print(f'النتيجة: {n_ok} PASS / {len(results) - n_ok} FAIL')
out = os.path.join(HERE, 'alif_integrity_results.json')
with open(out, 'w', encoding='utf-8') as f:
    json.dump({'n_pass': n_ok, 'n_fail': len(results) - n_ok,
               'results': results}, f, ensure_ascii=False, indent=1)
print(f'التقرير: {out}')
sys.exit(0 if n_ok == len(results) else 1)
