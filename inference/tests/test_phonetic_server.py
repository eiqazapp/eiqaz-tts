#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""اختبار الخيار المستقل «النطق المصري الصوتي» عبر الخادم الفعلي
=============================================================================
يرفع webapp.py كما يشغّله المستخدم ويفحص التكامل الكامل (المهمة §7/§13):

  P — المعاينة: تقبل phonetic (spell/diacritize/off) وتعيد حالة النص
      (detected/density/will_convert)؛ النص المشكول يظهر will_convert=false.
  G — التوليد الدفعي بالنظامين: صوت فعلي + job.phonetic/phonetic_status
      + النص المعالج محفوظ + سلامة الحروف (النظام 2).
  V — النص المشكول مع الوضع الصوتي: يُحفظ (preserved_diacritized) —
      الهمزات والألفات والتاء المربوطة كما وردت في مخرج المهمة.
  L — التوافق الرجعي: طلب بلا phonetic يعمل كما كان؛ قيمة غير معروفة
      تُعامل off (لا انهيار).
  W — بث WebSocket بوضع spell: started سليم، chunks تحمل phonetic meta،
      نهاية end تحمل phonetic_status، والإلغاء الفوري يعمل.
  R — الوضع المصري القائم يعمل بعد استخدام صوتي (عزل الجلسة).

الاستخدام (من مجلد inference/):
    python tests/test_phonetic_server.py
يكتب tests/phonetic_server_results.json + تسجيلات في tests/phonetic_audio/.
"""
import base64
import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import time
import urllib.request
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
INF = os.path.dirname(HERE)
AUDIO_DIR = os.path.join(HERE, 'phonetic_audio')
os.makedirs(AUDIO_DIR, exist_ok=True)

RESULTS = {'sections': {}, 'failures': [], 'n_pass': 0, 'n_fail': 0,
           'texts': {}, 'wavs': []}


def record(section, name, ok, detail=None):
    sec = RESULTS['sections'].setdefault(section, {'pass': [], 'fail': []})
    (sec['pass'] if ok else sec['fail']).append(name)
    if not ok and detail is not None:
        RESULTS['failures'].append(
            {'section': section, 'test': name, 'detail': str(detail)[:400]})
    print(('[PASS] ' if ok else '[FAIL] ') + f'[{section}] {name}')


def _free_port():
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_http(url, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url, timeout=3)
            return True
        except urllib.error.HTTPError:
            return True
        except Exception:                                    # noqa: BLE001
            time.sleep(1.5)
    return False


def post_json(url, obj, timeout=300):
    req = urllib.request.Request(
        url, data=json.dumps(obj).encode(),
        headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


BASE = ('النموذج اللغوي بيبعت النص على دفعات، والمحرك لازم يتكلم فورًا '
        'من أول دفعة، والصوت لازم يفضل شغال بدون انتظار، والمقاطعة لازم '
        'توقف كل حاجة في نفس اللحظة، وفي الآخر نقيس كل الأزمنة ونقارن النسخ.')
DIAC_TXT = 'اَلنَّمُوذَجُ اَللُّغَوِيُّ يُبْعِثُ اَلنَّصَّ عَلَى دُفَعَاتٍ'

AR_LET = lambda c: '\u0621' <= c <= '\u064A' and c != '\u0640'
skel = lambda s: ''.join(c for c in s if AR_LET(c))


def wait_job(base_url, job_id, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        with urllib.request.urlopen(
                base_url + '/api/status?job=' + str(job_id),
                timeout=10) as r:
            j = json.loads(r.read())
        if j.get('status') in ('done', 'error'):
            return j
        time.sleep(1.2)
    return None


def generate(base_url, job, tag):
    d = post_json(base_url + '/api/generate', job)
    job_id = d.get('job_id')
    if not job_id:
        record('G', f'{tag}: queued', False, d)
        return None, None
    final = wait_job(base_url, job_id)
    if not final or final.get('status') != 'done':
        record('G', f'{tag}: completed', False, final)
        return None, None
    record('G', f'{tag}: completed', True)
    with urllib.request.urlopen(
            base_url + '/api/audio?job=' + str(job_id), timeout=60) as r:
        wav = r.read()
    path = os.path.join(AUDIO_DIR, f'{tag}.wav')
    with open(path, 'wb') as f:
        f.write(wav)
    RESULTS['wavs'].append({'file': path, 'tag': tag, 'bytes': len(wav),
                            'md5': hashlib.md5(wav).hexdigest()})
    record('G', f'{tag}: wav saved', len(wav) > 8000, len(wav))
    return final, path


def main():
    print('=' * 72)
    print('اختبار النطق المصري الصوتي — الخادم الفعلي (webapp.py)')
    print('=' * 72)
    port = _free_port()
    base_url = f'http://127.0.0.1:{port}'
    log_path = os.path.join(HERE, 'phonetic_server.log')
    logf = open(log_path, 'w', encoding='utf-8')
    proc = subprocess.Popen(
        [sys.executable, os.path.join(INF, 'webapp.py'),
         '--port', str(port), '--no-browser'],
        cwd=INF, stdout=logf, stderr=subprocess.STDOUT)
    try:
        if not wait_http(base_url + '/api/checkpoints', timeout=240):
            raise SystemExit('لم يبدأ webapp.py — انظر ' + log_path)
        print(f'الخادم جاهز {base_url} (pid {proc.pid})')

        # ---- P: المعاينة ---------------------------------------------------
        for mode in ('spell', 'diacritize'):
            d = post_json(base_url + '/api/preview',
                          {'text': BASE, 'dialect': 'egy', 'split': True,
                           'diacritize': 'auto', 'phonetic': mode})
            ph = d.get('phonetic') or {}
            record('P', f'preview phonetic={mode} info',
                   ph.get('mode') == mode
                   and ph.get('detected') == 'undiacritized'
                   and ph.get('will_convert') is True, d)
        d = post_json(base_url + '/api/preview',
                      {'text': DIAC_TXT, 'dialect': 'egy', 'split': True,
                       'diacritize': 'auto', 'phonetic': 'spell'})
        ph = d.get('phonetic') or {}
        record('P', 'preview diacritized text → will_convert=false',
               ph.get('detected') == 'diacritized'
               and ph.get('will_convert') is False, ph)
        # بلا phonetic: لا حقل (توافق رجعي)
        d = post_json(base_url + '/api/preview',
                      {'text': BASE, 'dialect': 'egy', 'split': True})
        record('P', 'preview legacy (no phonetic) works',
               'n_chunks' in d and d.get('phonetic') is None, d)
        # قيمة غير معروفة → off (لا انهيار)
        d = post_json(base_url + '/api/preview',
                      {'text': BASE, 'dialect': 'egy', 'split': True,
                       'phonetic': 'bogus'})
        record('P', 'preview bogus phonetic → off',
               'n_chunks' in d and d.get('phonetic') is None, d)

        # ---- G: توليد بالنظامين --------------------------------------------
        f_d, _ = generate(base_url, {
            'text': BASE, 'dialect': 'egy', 'split': True,
            'diacritize': 'auto', 'phonetic': 'diacritize',
            'speaker': 0, 'pace': 1.0, 'denoise': 0.005}, 'ph_diacritize')
        if f_d:
            record('G', 'job fields: phonetic=diacritize',
                   f_d.get('phonetic') == 'diacritize'
                   and f_d.get('phonetic_status') == 'converted', f_d)
            RESULTS['texts']['diacritize'] = f_d.get('phonetic_text', '')
            record('G', 'diacritize keeps skeleton',
                   skel(f_d.get('phonetic_text', '')) == skel(BASE),
                   f_d.get('phonetic_text', ''))
        f_s, _ = generate(base_url, {
            'text': BASE, 'dialect': 'egy', 'split': True,
            'diacritize': 'auto', 'phonetic': 'spell',
            'speaker': 0, 'pace': 1.0, 'denoise': 0.005}, 'ph_spell')
        if f_s:
            record('G', 'job fields: phonetic=spell',
                   f_s.get('phonetic') == 'spell'
                   and f_s.get('phonetic_status') == 'converted', f_s)
            RESULTS['texts']['spell'] = f_s.get('phonetic_text', '')
            record('G', 'spell differs from diacritize text',
                   f_s.get('phonetic_text', '')
                   != (f_d or {}).get('phonetic_text', 'X'))
        # النظامان يعطيان صوتًا مختلفًا (تحويل حقيقي لا اسم)
        w = {x['tag']: x['md5'] for x in RESULTS['wavs']}
        if 'ph_diacritize' in w and 'ph_spell' in w:
            record('G', 'spell ≠ diacritize audio',
                   w['ph_spell'] != w['ph_diacritize'])

        # ---- V: النص المشكول يُحفظ عبر الخادم ------------------------------
        f_v, _ = generate(base_url, {
            'text': DIAC_TXT, 'dialect': 'egy', 'split': True,
            'diacritize': 'auto', 'phonetic': 'spell',
            'speaker': 0, 'pace': 1.0, 'denoise': 0.005}, 'ph_preserved')
        if f_v:
            record('V', 'preserved_diacritized status',
                   f_v.get('phonetic_status') == 'preserved_diacritized',
                   f_v.get('phonetic_status'))
            record('V', 'preserved text letters exact',
                   skel(f_v.get('phonetic_text', '')) == skel(DIAC_TXT),
                   f_v.get('phonetic_text', ''))

        # ---- L: توافق رجعي --------------------------------------------------
        f_l, _ = generate(base_url, {
            'text': 'والمقاطعة لازم توقف كل حاجة في نفس اللحظة',
            'dialect': 'egy', 'split': True, 'diacritize': 'auto',
            'speaker': 0, 'pace': 1.0, 'denoise': 0.005}, 'legacy_egy')
        if f_l:
            record('L', 'legacy job works (no phonetic)',
                   f_l.get('status') == 'done'
                   and f_l.get('phonetic') in (None, 'off'), f_l.get('phonetic'))
        f_b, _ = generate(base_url, {
            'text': 'والمقاطعة لازم توقف كل حاجة',
            'dialect': 'egy', 'split': True, 'diacritize': 'auto',
            'phonetic': 'bogus',
            'speaker': 0, 'pace': 1.0, 'denoise': 0.005}, 'bogus_off')
        if f_b:
            record('L', 'bogus phonetic → off (audio generated)',
                   f_b.get('status') == 'done', f_b.get('phonetic'))

        # ---- R: الوضع المصري بعد استخدام صوتي (عزل الجلسة) -----------------
        f_r, _ = generate(base_url, {
            'text': 'والمقاطعة لازم توقف كل حاجة في نفس اللحظة',
            'dialect': 'egy', 'split': True, 'diacritize': 'auto',
            'speaker': 0, 'pace': 1.0, 'denoise': 0.005}, 'egy_after_phonetic')
        w = {x['tag']: x['md5'] for x in RESULTS['wavs']}
        if f_r and 'legacy_egy' in w:
            record('R', 'egy mode identical after phonetic usage',
                   w.get('egy_after_phonetic') == w.get('legacy_egy'))

        # ---- W: بث WebSocket بوضع spell ------------------------------------
        try:
            key = base64.b64encode(os.urandom(16)).decode()
            s = socket.create_connection(('127.0.0.1', port), timeout=30)
            s.sendall(
                (f'GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n'
                 f'Upgrade: websocket\r\nConnection: Upgrade\r\n'
                 f'Sec-WebSocket-Key: {key}\r\n'
                 f'Sec-WebSocket-Version: 13\r\n\r\n').encode())
            resp = b''
            while b'\r\n\r\n' not in resp:
                resp += s.recv(4096)
            assert b'101' in resp.split(b'\r\n')[0], resp[:100]

            def ws_send(sock, obj):
                data = json.dumps(obj).encode()
                hdr = bytearray([0x81])
                n = len(data)
                if n < 126:
                    hdr.append(0x80 | n)
                elif n < 65536:
                    hdr.append(0x80 | 126)
                    hdr += struct.pack('>H', n)
                mask = os.urandom(4)
                hdr += mask
                sock.sendall(bytes(hdr) + bytes(
                    b ^ mask[i % 4] for i, b in enumerate(data)))

            def ws_recv(sock, timeout=60):
                """إطار نصي واحد (يتخطى الإطارات الثنائية — PCM الصوت)."""
                sock.settimeout(timeout)
                while True:
                    hdr = b''
                    while len(hdr) < 2:
                        c = sock.recv(2 - len(hdr))
                        if not c:
                            return None
                        hdr += c
                    opcode = hdr[0] & 0x0F
                    ln = hdr[1] & 0x7F
                    if ln == 126:
                        ln = struct.unpack('>H', sock.recv(2))[0]
                    elif ln == 127:
                        ln = struct.unpack('>Q', sock.recv(8))[0]
                    payload = b''
                    while len(payload) < ln:
                        payload += sock.recv(ln - len(payload))
                    if opcode != 0x1:            # ثنائي/ping → تخطَّ
                        continue
                    return json.loads(payload.decode('utf-8'))

            ws_send(s, {'type': 'start', 'speaker': 0, 'dialect': 'egy',
                        'diacritize': 'auto', 'phonetic': 'spell',
                        'pace': 1.0, 'denoise': 0.005})
            started = ws_recv(s)
            record('W', 'ws started with phonetic=spell',
                   started.get('type') == 'started', started)
            ws_send(s, {'type': 'feed', 'text': BASE})
            ws_send(s, {'type': 'finish'})
            chunk_meta = None
            end_stats = None
            t0 = time.time()
            while time.time() - t0 < 300:
                m = ws_recv(s)
                if m is None:
                    break
                if m.get('type') == 'chunk':
                    chunk_meta = m
                elif m.get('type') == 'end':
                    end_stats = m
                    break
            if chunk_meta:
                record('W', 'chunk meta carries phonetic fields',
                       chunk_meta.get('phonetic') == 'spell'
                       and chunk_meta.get('phonetic_status') == 'converted',
                       chunk_meta)
            else:
                record('W', 'chunk meta carries phonetic fields', False,
                       'لا مقطع وصل')
            if end_stats:
                st = end_stats.get('stats') or {}
                record('W', 'end stats carry phonetic_status',
                       st.get('phonetic') == 'spell'
                       and st.get('phonetic_status') == 'converted', st)
            else:
                record('W', 'end stats carry phonetic_status', False,
                       'لا نهاية وصلت')
            s.close()
        except Exception as e:                               # noqa: BLE001
            record('W', 'ws stream with phonetic', False,
                   f'{type(e).__name__}: {e}')

        # ---- W2: إلغاء فوري مع الوضع الصوتي ---------------------------------
        try:
            key = base64.b64encode(os.urandom(16)).decode()
            s = socket.create_connection(('127.0.0.1', port), timeout=30)
            s.sendall(
                (f'GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n'
                 f'Upgrade: websocket\r\nConnection: Upgrade\r\n'
                 f'Sec-WebSocket-Key: {key}\r\n'
                 f'Sec-WebSocket-Version: 13\r\n\r\n').encode())
            resp = b''
            while b'\r\n\r\n' not in resp:
                resp += s.recv(4096)
            assert b'101' in resp.split(b'\r\n')[0], resp[:100]

            def ws_send2(sock, obj):
                data = json.dumps(obj).encode()
                hdr = bytearray([0x81])
                n = len(data)
                if n < 126:
                    hdr.append(0x80 | n)
                elif n < 65536:
                    hdr.append(0x80 | 126)
                    hdr += struct.pack('>H', n)
                else:
                    hdr.append(0x80 | 127)
                    hdr += struct.pack('>Q', n)
                mask = os.urandom(4)
                hdr += mask
                sock.sendall(bytes(hdr) + bytes(
                    b ^ mask[i % 4] for i, b in enumerate(data)))

            ws_send2(s, {'type': 'start', 'speaker': 0, 'dialect': 'egy',
                         'diacritize': 'auto', 'phonetic': 'diacritize',
                         'pace': 1.0, 'denoise': 0.005})
            ws_send2(s, {'type': 'feed', 'text': BASE[:80]})
            time.sleep(0.4)
            ws_send2(s, {'type': 'interrupt'})
            got_interrupted = False
            t0 = time.time()
            while time.time() - t0 < 60:
                s.settimeout(5)
                try:
                    hdr = s.recv(2)
                    if not hdr or len(hdr) < 2:
                        break
                    if (hdr[0] & 0x0F) != 0x1:      # ثنائي → تخطَّ
                        ln = hdr[1] & 0x7F
                        if ln == 126:
                            ln = struct.unpack('>H', s.recv(2))[0]
                        elif ln == 127:
                            ln = struct.unpack('>Q', s.recv(8))[0]
                        payload = b''
                        while len(payload) < ln:
                            payload += s.recv(ln - len(payload))
                        continue
                    ln = hdr[1] & 0x7F
                    if ln == 126:
                        ln = struct.unpack('>H', s.recv(2))[0]
                    payload = b''
                    while len(payload) < ln:
                        payload += s.recv(ln - len(payload))
                    try:
                        m = json.loads(payload.decode('utf-8'))
                    except Exception:                        # noqa: BLE001
                        continue
                    if m.get('type') == 'interrupted':
                        got_interrupted = True
                        break
                except socket.timeout:
                    continue
            record('W2', 'interrupt with phonetic active',
                   got_interrupted)
            s.close()
        except Exception as e:                               # noqa: BLE001
            record('W2', 'interrupt with phonetic active', False,
                   f'{type(e).__name__}: {e}')

    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except Exception:                                    # noqa: BLE001
            proc.kill()
        logf.close()

    for sec in RESULTS['sections'].values():
        RESULTS['n_pass'] += len(sec['pass'])
        RESULTS['n_fail'] += len(sec['fail'])
    print('\n' + '=' * 72)
    print(f'النتيجة: {RESULTS["n_pass"]} PASS / {RESULTS["n_fail"]} FAIL')
    out = os.path.join(HERE, 'phonetic_server_results.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1)
    print(f'التقرير: {out}')
    sys.exit(0 if RESULTS['n_fail'] == 0 else 1)


if __name__ == '__main__':
    main()
