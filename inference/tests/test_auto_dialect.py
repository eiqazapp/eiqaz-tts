#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""اختبار الوضع «تلقائي» — كشف اللهجة واختيار المعالجة (Eiqaz v1)
=============================================================================
يغطي مواصفة المهمة كاملة:

  1) كشف الوحدة: جملة مصرية خالصة / فصحى خالصة / مختلطة (جملة-بجملة) /
     غامضة قصيرة / إنجليزية / أرقام وترقيم / الجملة الأساسية.
  2) التكافؤ السلوكي: prepare_text_rich(auto) يعيد dialect_resolved
     ويتصرف تمامًا كالوضع المحسوم يدويًا (نفس النص النهائي حرفيًا).
  3) عدم فقد الحروف الأساسية في الوضع التلقائي (كل الأوضاع الثلاثة).
  4) عدم اختيار نفس الوضع دائمًا (تباين القرارات على مجموعة متنوعة).
  5) توافق الطلبات القديمة: egy/msa كما هما بلا أي تغيير.
  6) الكشف على الخام لا المشكول (مقاومة الكثافة الزائفة بعد catt).

الاستخدام (من مجلد inference/):
    python tests/test_auto_dialect.py
يكتب tests/auto_dialect_results.json ويعيد رمز خروج 0 عند النجاح.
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

import eqz_dialect                                        # noqa: E402
import infer                                              # noqa: E402

DIAC = re.compile(r'[\u064B-\u0652]')
PUNCT = re.compile(r'[،.,؛.!؟?:…"]')

results = []


def check(case_id, ok, detail=''):
    results.append({'id': case_id, 'ok': bool(ok), 'detail': str(detail)})
    print(f"{'PASS' if ok else 'FAIL'}  {case_id}"
          + (f" — {detail}" if detail and not ok else ''))


def skel(text):
    """هيكل الحروف الأساسية (بلا حركات ولا ترقيم) للمقارنة."""
    return PUNCT.sub('', DIAC.sub('', text)).replace(' ', '')


# ---------------------------------------------------------------------------
# 1) حالات الكشف المطلوبة في المواصفة
# ---------------------------------------------------------------------------
DETECT_CASES = [
    # (نص، اللهجة المتوقعة، السبب)
    ('دلوقتي هنبدأ الدرس يا عمر', 'egy', 'مصرية خالصة'),
    ('إزيك يا صاحبي عامل إيه النهارده', 'egy', 'مصرية خالصة'),
    ('بكرة هنعمل تجربة جديدة', 'egy', 'مصرية خالصة (هـ-المستقبل)'),
    ('سيتم عقد الاجتماع الذي تحدث عنه المدير غدًا حيث إن الجدول مكتمل',
     'msa', 'فصحى خالصة'),
    ('سَنَتَعَلَّمُ الْيَوْمَ مَعْنَى التَّفْكِيرِ الْمَنْطِقِيِّ',
     'msa', 'فصحى مشكولة كاملة'),
    ('يمكن للنظام أن يعالج النصوص أيضًا، كما أنه يعمل بشكل مستقر',
     'msa', 'فصحى خالصة'),
    ('هو هنا', 'egy', 'غامضة قصيرة — احتياطي مصري موثق'),
    ('الشغل تمام', 'egy', 'غامضة — احتياطي'),
    ('شغّل الmeeting الجديد بكرة', 'egy', 'كلمات إنجليزية — احتياطي'),
    ('حمّل الupdate بتاع الwindows من على الlink', 'egy',
     'إنجليزية + بتاع عامية'),
    ('عندي 5 مقاطع و3 قوانين', 'egy', 'أرقام — احتياطي'),
    ('خلينا الساعة 7 الصبح ونرجع 3 العصر، تمام؟', 'egy',
     'أرقام وعلامات ترقيم'),
]
for text, want, why in DETECT_CASES:
    got = eqz_dialect.detect_dialect(text)['dialect']
    check(f'detect:{why}', got == want,
          f'{got} != {want} | {eqz_dialect.detect_dialect(text)["reason"]}')

# ---------------------------------------------------------------------------
# 2) الجملة الأساسية للمهمة — مصرية (بيبعت/لازم/حاجة)
# ---------------------------------------------------------------------------
BASE = ('النموذج اللغوي بيبعت النص على دفعات، والمحرك لازم يتكلم فورًا من '
        'أول دفعة، والصوت لازم يفضل شغال بدون انتظار، والمقاطعة لازم توقف '
        'كل حاجة في نفس اللحظة، وفي الآخر نقيس كل الأزمنة ونقارن النسخ.')
check('detect:base-sentence',
      eqz_dialect.detect_dialect(BASE)['dialect'] == 'egy',
      eqz_dialect.detect_dialect(BASE)['reason'])

# ---------------------------------------------------------------------------
# 3) نص مختلط جملة-بجملة: وحدة الحسم = الجملة
# ---------------------------------------------------------------------------
MIXED = ('دلوقتي هنبدأ التجربة. سيتم قياس الأزمنة التي تحدث عنها المعلم '
         'حيث إن الدقة مهمة. إحنا بنقارن النسخ وبعدين نقرر.')
sent_dialects = [eqz_dialect.detect_dialect(s)['dialect']
                 for s in eqz_dialect.split_sentences(MIXED)]
check('detect:mixed-per-sentence',
      sent_dialects == ['egy', 'msa', 'egy'],
      f'got {sent_dialects}')

# ---------------------------------------------------------------------------
# 4) تباين القرار — لا يختار وضعًا واحدًا دائمًا
# ---------------------------------------------------------------------------
all_decisions = {eqz_dialect.detect_dialect(t)['dialect']
                 for t, _, _ in DETECT_CASES}
check('detect:variance', all_decisions == {'egy', 'msa'},
      f'القرارات {all_decisions} — لا تباين')

# ---------------------------------------------------------------------------
# 5) التكافؤ السلوكي: auto == الوضع المحسوم يدويًا (نفس النص النهائي)
# ---------------------------------------------------------------------------
EQUIV_CASES = [
    ('دلوقتي هنبدأ الدرس يا عمر', 'egy'),
    ('والمقاطعة لازم توقف كل حاجة', 'egy'),
    ('سيتم عقد الاجتماع الذي تحدث عنه المدير غدًا', 'msa'),
    ('عندي 5 مقاطع و3 قوانين', 'egy'),
]
for text, dialect in EQUIV_CASES:
    case_id = f'equiv:{text[:22]}'
    try:
        r_auto = infer.prepare_text_rich(text, 'auto', 'auto')
        r_fixed = infer.prepare_text_rich(text, 'auto', dialect)
        ok = (r_auto['dialect_resolved'] == dialect
              and r_auto['text'] == r_fixed['text']
              and r_auto['diacritize'] == r_fixed['diacritize'])
        check(case_id, ok,
              f'auto={r_auto["dialect_resolved"]} fixed={dialect}'
              f' | text same: {r_auto["text"] == r_fixed["text"]}')
    except Exception as e:                                  # noqa: BLE001
        check(case_id, False, f'exception: {e}')

# ---------------------------------------------------------------------------
# 6) عدم فقد الحروف الأساسية — الأوضاع الثلاثة على الجملة الأساسية
# ---------------------------------------------------------------------------
for mode, dialect in (('egyptian', 'egy'), ('fusha', 'egy'),
                      ('manual', 'egy'), ('auto', 'auto'),
                      ('auto', 'msa')):
    case_id = f'letters:{mode}/{dialect}'
    try:
        r = infer.prepare_text_rich(BASE, mode, dialect)
        ok = skel(r['text']) == skel(BASE)
        check(case_id, ok,
              f'\n  في: {skel(BASE)[:70]}\n  خارج: {skel(r["text"])[:70]}')
    except Exception as e:                                  # noqa: BLE001
        check(case_id, False, f'exception: {e}')

# ---------------------------------------------------------------------------
# 7) توافق الطلبات القديمة — egy/msa بلا أي تغيير
# ---------------------------------------------------------------------------
for dialect in ('egy', 'msa'):
    case_id = f'legacy:{dialect}'
    try:
        r = infer.prepare_text_rich('والمقاطعة قال', 'manual', dialect)
        ok = r['dialect_resolved'] == dialect and skel(r['text']) == \
            skel('والمقاطعة قال')
        check(case_id, ok, f'resolved={r["dialect_resolved"]}')
    except Exception as e:                                  # noqa: BLE001
        check(case_id, False, f'exception: {e}')

# ---------------------------------------------------------------------------
# 8) الكشف على الخام لا المشكول — المسار يحسم قبل أي تشكيل آلي
# ---------------------------------------------------------------------------
EGY_VOCALIZED = infer.prepare_text_rich(BASE, 'egyptian', 'egy')['text']
# إثبات الفخ: الكشف على المشكول آليًا ينقلب فصحى (كثافة زائفة 0.87+لن)
vocalized_flip = eqz_dialect.detect_dialect(EGY_VOCALIZED)['dialect'] == 'msa'
# التوكيد المطلوب: المسار الفعلي (auto) حسم على الخام → مصري رغم الفخ
r_auto_base = infer.prepare_text_rich(BASE, 'auto', 'auto')
check('raw-not-vocalized:resolves-on-raw',
      vocalized_flip and r_auto_base['dialect_resolved'] == 'egy',
      f'الفخ={vocalized_flip}، حسم المسار={r_auto_base["dialect_resolved"]}'
      ' — المسار يجب أن يحسم على الخام')

# ---------------------------------------------------------------------------
# 9) زمن الكشف — خفة الملحقة (متطلب CPU/زمن الاستجابة)
# ---------------------------------------------------------------------------
import time                                               # noqa: E402
t0 = time.perf_counter()
for _ in range(100):
    eqz_dialect.detect_dialect(BASE)
ms = (time.perf_counter() - t0) * 10  # لكل استدعاء
check('perf:detect-under-1ms', ms < 1.0,
      f'{ms:.3f} مللي لكل جملة (الجملة الأساسية كاملة)')

# ---------------------------------------------------------------------------
n_ok = sum(1 for r in results if r['ok'])
print('\n' + '=' * 70)
print(f'النتيجة: {n_ok} PASS / {len(results) - n_ok} FAIL')
out = os.path.join(HERE, 'auto_dialect_results.json')
with open(out, 'w', encoding='utf-8') as f:
    json.dump({'n_pass': n_ok, 'n_fail': len(results) - n_ok,
               'results': results}, f, ensure_ascii=False, indent=1)
print(f'التقرير: {out}')
sys.exit(0 if n_ok == len(results) else 1)
