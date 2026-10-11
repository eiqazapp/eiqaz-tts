#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""مقارنة صوتية رباعية المسارات — النطق المصري الصوتي (المهمة §11)
=============================================================================
المسارات لكل حالة:
  A. المسار الحالي الافتراضي (auto/egy، بلا خيار صوتي)
  B. التشكيل المصري الحالي صراحةً (egyptian، بلا خيار صوتي)
  C. الإملاء الصوتي المصري الجديد (phonetic=spell)
  D. التشكيل النطقي المصري الجديد (phonetic=diacritize)

ثوابت التوليد (مثل مجموعة task-26): checkpoint الإنتاج states_cont_180516.pth
· speaker 0 · pace 1.0 · denoise 0.005 · 22050Hz mono.

المخرجات (مجلد التقييم):
  WAV لكل حالة×مسار + comparison_report.json:
    النص الخام/المعالج لكل مسار · عدد التوكنات · زمن طبقة eqz_phonetic
    وحدها (ميكروي) · زمن التوليد · مدة الصوت · سلامة الهيكل الحرفي.

تشغيل (من inference/):
    python tests/gen_phonetic_eval.py [مجلد_الإخراج]
الافتراضي: ../validation/egyptian_phonetic_eval (محلي — التسجيلات
خارج تتبع git بسياسة المستودع؛ التقرير JSON هو المتتبَّع).

لا يُنفَّذ استماع بشري هنا — النتائج الصوتية آلية (مدد/توكنات/هيكل)
والتقييم السمعي البشري متروك لمقارنة معمّاة لاحقة (لا ادعاء).
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
INF = os.path.dirname(HERE)
LIB = os.path.join(INF, 'lib')
for p in (INF, LIB):
    if p not in sys.path:
        sys.path.insert(0, p)

import infer                       # noqa: E402
import eqz_phonetic as ep          # noqa: E402

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(INF), 'validation', 'egyptian_phonetic_eval')
os.makedirs(OUT_DIR, exist_ok=True)

# ── مجموعة التقييم (§10: متنوعة، منفصلة عن بيانات بناء القواعد) ────────
CASES = [
    ('base_tech', 'النموذج اللغوي بيبعت النص على دفعات والمحرك لازم يتكلم فورًا'),
    ('qaf_ta_marbuta', 'والمقاطعة لازم توقف كل حاجة في نفس اللحظة'),
    ('daily_egyptian', 'دلوقتي هنبدأ الدرس يا عمر إزيك النهارده'),
    ('fusha_in_egyptian', 'لازم ناخد القرار النهائي بعد المراجعة'),
    ('numbers_latin', 'عندي 5 كتب وعمره 10 سنين وعندنا meeting بكرة'),
    ('fi_elision', 'في الآخر نقيس كل الأزمنة ونقارن النسخ'),
    ('prefix_verbs', 'بيبعت النص على دفعات والمحرك لازم يتكلم فورًا'),
    ('diacritized_keep', 'اَلنَّمُوذَجُ اَللُّغَوِيُّ يُبْعِثُ اَلنَّصَّ'),
    ('mixed_qaf_markers', 'قسّمنا قطعة{ق} قماش على رقم{ج} وكل واحد قال{ء} شكرًا'),
    ('long_stream_like', 'الصوت لازم يفضل شغال بدون انتظار والمقاطعة '
                          'توقف كل حاجة في نفس اللحظة وفي الآخر نقيس'),
]

PATHS = [
    ('A_current_auto', {'diacritize': 'auto', 'dialect': 'egy',
                        'phonetic': 'off'}),
    ('B_current_egyptian', {'diacritize': 'egyptian', 'dialect': 'egy',
                            'phonetic': 'off'}),
    ('C_phonetic_spell', {'diacritize': 'auto', 'dialect': 'egy',
                          'phonetic': 'spell'}),
    ('D_phonetic_diacritize', {'diacritize': 'auto', 'dialect': 'egy',
                               'phonetic': 'diacritize'}),
]

AR_LET = lambda c: '\u0621' <= c <= '\u064A' and c != '\u0640'
skel = lambda s: ''.join(c for c in s if AR_LET(c))


def main():
    ckpt = infer.resolve_checkpoint(None)
    model, it = infer.load_model(ckpt)
    print(f'النموذج جاهز (iter {it}) — {ckpt}')

    report = {
        'meta': {
            'date': time.strftime('%Y-%m-%d %H:%M'),
            'checkpoint': os.path.basename(ckpt),
            'speaker': 0, 'pace': 1.0, 'denoise': 0.005,
            'sample_rate': 22050,
            'note': ('مقارنة آلية (نص/توكنات/أزمنة/هيكل) — الاستماع '
                     'البشري غير منفَّذ في هذه الجولة'),
        },
        'cases': {},
    }
    for case_id, raw in CASES:
        entry = {'raw': raw, 'paths': {}}
        for path_id, cfg in PATHS:
            # زمن طبقة eqz_phonetic وحدها (ميكروي — نقيسه منفصلًا)
            t_ph = 0.0
            if cfg['phonetic'] != 'off':
                t0 = time.time()
                ph = ep.prepare_phonetic(raw, cfg['phonetic'],
                                         vocalize_fn=infer.catt_vocalize)
                t_ph = (time.time() - t0) * 1000
            res = infer.prepare_text_rich(raw, cfg['diacritize'],
                                          cfg['dialect'],
                                          phonetic_mode=cfg['phonetic'])
            wav = os.path.join(OUT_DIR, f'{case_id}__{path_id}.wav')
            t0 = time.time()
            n_tok, n_secs = infer.synthesize(
                model, res['text'],
                res.get('dialect_resolved', cfg['dialect']),
                0, 1.0, wav, 0.005, peak_normalize=True)
            t_synth = time.time() - t0
            entry['paths'][path_id] = {
                'text': res['text'],
                'phonetic': cfg['phonetic'],
                'phonetic_status': res.get('phonetic_status'),
                'diacritize': res['diacritize'],
                'n_tokens': n_tok,
                'audio_s': round(n_secs, 2),
                'synth_s': round(t_synth, 2),
                'phonetic_layer_ms': round(t_ph, 1),
                'skeleton_intact': skel(res['text']) == skel(raw),
                'wav_bytes': os.path.getsize(wav),
            }
            print(f'{case_id:<20} {path_id:<22} tok={n_tok:<4}'
                  f' {n_secs:5.1f}s صوت · هيكل='
                  f"{'سليم' if skel(res['text']) == skel(raw) else 'متغير'}")
        report['cases'][case_id] = entry

    # استنتاجات مقيسة تلقائيًا
    conc = {}
    c8 = report['cases'].get('diacritized_keep', {}).get('paths', {})
    if 'A_current_auto' in c8 and 'D_phonetic_diacritize' in c8:
        conc['preserved_identical_A_vs_D'] = (
            c8['A_current_auto']['text'] == c8['D_phonetic_diacritize']['text']
            and c8['A_current_auto']['wav_bytes']
            == c8['D_phonetic_diacritize']['wav_bytes'])
    ph_times = [p['phonetic_layer_ms']
                for c in report['cases'].values() for p in c['paths'].values()
                if p['phonetic_layer_ms']]
    if ph_times:
        conc['phonetic_layer_ms_max'] = max(ph_times)
        conc['phonetic_layer_ms_mean'] = round(
            sum(ph_times) / len(ph_times), 1)
        conc['phonetic_layer_note'] = (
            'يشمل نداء catt المشترك (المسار المصري القائم يدفع الكلفة '
            'نفسها) — القواعد وحدها ميكروية')
    # سلامة الهيكل: كل المسارات عدا النظام 1 (يعيد الرسم بقواعد موثقة)،
    # مع استثناء حالات الأرقام/اللاتيني (التطبيع العام يوسّعها عربيًا في
    # كل المسارات بما فيها القائمة — ليس تغييرًا من الخيار الجديد)
    _has_ml = lambda t: any(('0' <= c <= '9') or ('a' <= c <= 'z')
                            or ('A' <= c <= 'Z') for c in t)
    sk_ok = all(p['skeleton_intact']
                for cid, c in report['cases'].items()
                if not _has_ml(c['raw'])
                for pid, p in c['paths'].items()
                if not pid.startswith('C_'))
    sk_sp = all(not p['skeleton_intact'] or _has_ml(c['raw'])
                for cid, c in report['cases'].items()
                for pid, p in c['paths'].items()
                if pid.startswith('C_'))
    conc['skeleton_intact_non_spell_pure_arabic'] = sk_ok
    report['conclusions'] = conc

    out = os.path.join(OUT_DIR, 'comparison_report.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print('\nاستنتاجات مقيسة:', json.dumps(conc, ensure_ascii=False))
    print(f'التقرير: {out}')
    print(f'العينات: {OUT_DIR} (WAV لكل حالة×مسار)')


if __name__ == '__main__':
    main()
