#!/usr/bin/env node
/**
 * auto_dialect.test.mjs — تكافؤ كشف اللهجة JS ↔ Python (الوضع «تلقائي»)
 * ====================================================================
 * 1) expected_dialect.json (مولّد من eqz_dialect.py البايثوني):
 *    تطابق dialect/egy_score/msa_score لكل حالة — إثبات أن المنفذين
 *    يتخذان نفس القرار بنفس الأدلة.
 * 2) splitIntoChunksAuto: التقسيم جملة-بجملة مع وسم كل مقطع بلهجته —
 *    النص المختلط يعطي مقاطع بلهجتين (لا يختار وضعًا واحدًا دائمًا).
 * 3) prepareTextRich بوضع auto: يعيد dialectResolved ولا يفقد حروفًا.
 *
 * التشغيل:  node web-exp/tests/auto_dialect.test.mjs
 * الخروج:   0 = PASS كامل
 */
'use strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, '..');

await import(join(ROOT, 'models', 'textpipe_data.js'));
await import(join(ROOT, 'textpipe.js'));
const TP = globalThis.TextPipe;

let pass = 0, fail = 0;
const bad = (id, detail) => { fail++; console.log(`FAIL  ${id} — ${detail}`); };
const good = (id) => { pass++; };

// ---- 1) التكافؤ مع المرجع البايثوني ---------------------------------------
const expected = JSON.parse(
  readFileSync(join(HERE, 'expected_dialect.json'), 'utf-8'));
for (const c of expected) {
  const got = TP.detectDialect(c.text);
  const same = got.dialect === c.dialect
    && got.egy_score === c.egy_score && got.msa_score === c.msa_score;
  if (same) good(`parity:${c.text.slice(0, 24)}`);
  else bad(`parity:${c.text.slice(0, 24)}`,
    `py=${c.dialect}/${c.egy_score}/${c.msa_score}`
    + ` js=${got.dialect}/${got.egy_score}/${got.msa_score}`);
}

// ---- 2) التقسيم التلقائي: وحدة الجملة --------------------------------------
{
  const MIXED = ('دلوقتي هنبدأ التجربة. سيتم قياس الأزمنة التي تحدث عنها '
    + 'المعلم حيث إن الدقة مهمة. إحنا بنقارن النسخ وبعدين نقرر.');
  const chunks = TP.splitIntoChunksAuto(MIXED);
  const dialects = chunks.map(c => c.dialect);
  const hasBoth = dialects.includes('egy') && dialects.includes('msa');
  if (hasBoth && chunks.length >= 2) {
    good('splitAuto:mixed-two-dialects');
  } else {
    bad('splitAuto:mixed-two-dialects', `dialects=${dialects.join(',')}`);
  }
  // كل المقاطع خام سليمة (بلا فقد حروف): إعادة تجميع النص تعيد كلماته
  // (حدود الجمل تُنزع منها علامات النهاية بحكم التقسيم القائم — متوقع)
  const rejoined = chunks.map(c => c.text).join(' ').replace(/\s+/g, ' ');
  const stripD = s => s.replace(/[\u064B-\u0652،.،؛.!؟?:…]/g, '');
  const wordsIn = MIXED.replace(/\s+/g, ' ').split(' ');
  const wordsOut = rejoined.split(' ');
  const allThere = wordsIn.every(w => stripD(w) &&
    wordsOut.some(o => stripD(o) === stripD(w)));
  if (allThere) good('splitAuto:words-preserved');
  else bad('splitAuto:words-preserved', `missing words in: ${rejoined}`);

  // نص مصري خالص → كل المقاطع egy (لا قلب كامل للفصحى)
  const pureEgy = TP.splitIntoChunksAuto(
    'دلوقتي هنبدأ الدرس يا عمر. هو بيقول للطالب انه جاهز.');
  if (pureEgy.every(c => c.dialect === 'egy')) good('splitAuto:pure-egy');
  else bad('splitAuto:pure-egy',
    pureEgy.map(c => c.dialect).join(','));

  // نص فصحى خالص → كل المقاطع msa
  const pureMsa = TP.splitIntoChunksAuto(
    'سيتم عقد الاجتماع الذي تحدث عنه المدير. حيث إن الجدول مكتمل، سوف يبدأ العمل غدًا.');
  if (pureMsa.every(c => c.dialect === 'msa')) good('splitAuto:pure-msa');
  else bad('splitAuto:pure-msa', pureMsa.map(c => c.dialect).join(','));
}

// ---- 3) prepareTextRich بوضع auto (manual حتمي بلا catt) -------------------
{
  const res = await TP.prepareTextRich('والمقاطعة لازم توقف كل حاجة',
    'manual', 'auto', null);
  if (res.dialectResolved === 'egy') good('prepare:auto-egy-resolved');
  else bad('prepare:auto-egy-resolved', `got ${res.dialectResolved}`);
  const stripD = s => s.replace(/[\u064B-\u0652]/g, '');
  const lettersIn = stripD('والمقاطعة لازم توقف كل حاجة').replace(/\s/g, '');
  const lettersOut = stripD(res.text).replace(/\s/g, '');
  if (lettersOut === lettersIn) good('prepare:auto-letters-intact');
  else bad('prepare:auto-letters-intact', `out=${res.text}`);

  const res2 = await TP.prepareTextRich(
    'سيتم عقد الاجتماع الذي تحدث عنه المدير غدًا', 'manual', 'auto', null);
  if (res2.dialectResolved === 'msa') good('prepare:auto-msa-resolved');
  else bad('prepare:auto-msa-resolved', `got ${res2.dialectResolved}`);
}

console.log(`\n=== النتيجة: ${pass} PASS / ${fail} FAIL ===`);
process.exit(fail ? 1 : 0);
