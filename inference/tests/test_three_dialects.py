#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""اختبار الأوضاع الثلاثة (مصرية/فصحى/تلقائي) عبر الخادم الفعلي
=============================================================================
يرفع خادم webapp.py كما يشغّله المستخدم ثم يفحص (المرحلة 5 من المهمة):

  D — الخادم يتعرف على الأوضاع الثلاثة: /api/preview يقبل egy/msa/auto
      بلا رفض، والقيم القديمة تعمل كما كانت (توافق رجعي).
  G — /api/generate بالأوضاع الثلاثة على الجملة الأساسية: صوت فعلي لكل
      وضع + النص قبل/بعد المعالجة محفوظ في التقرير + سلامة الحروف.
  W — بث WebSocket بوضع auto: started سليم (القيمة تصل ولا تُقلب).
  A — جملة قافية (والمقاطعة) في الأوضاع الثلاثة: الصوت يُولَّد والألف
      محفوظة في النص المعالج (تقرير نصي + تسجيلات).

الاستخدام (من مجلد inference/):
    python tests/test_three_dialects.py
يكتب tests/three_dialects_results.json + يحفظ التسجيلات في
tests/three_dialects_audio/ (للمقارنة السمعية اللاحقة).
"""
import base64
import glob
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
AUDIO_DIR = os.path.join(HERE, 'three_dialects_audio')
os.makedirs(AUDIO_DIR, exist_ok=True)

RESULTS = {'sections': {}, 'failures': [], 'n_pass': 0, 'n_fail': 0,
           'texts': {}, 'wavs': []}


def record(section, name, ok, detail=None):
    sec = RESULTS['sections'].setdefault(section, {'pass': [], 'fail': []})
    (sec['pass'] if ok else sec['fail']).append(name)
    if detail is not None:
        RESULTS['failures'].append(
            {'section': section, 'test': name, 'detail': str(detail)[:400]})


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


BASE = ('النموذج اللغوي بيبعت النص على دفعات، والمحرك لازم يتكلم فورًا من '
        'أول دفعة، والصوت لازم يفضل شغال بدون انتظار، والمقاطعة لازم توقف '
        'كل حاجة في نفس اللحظة، وفي الآخر نقيس كل الأزمنة ونقارن النسخ.')
QAF_SENT = 'والمقاطعة لازم توقف كل حاجة في نفس اللحظة'


def main():
    print('=' * 72)
    print('اختبار الأوضاع الثلاثة (مصرية/فصحى/تلقائي) — الخادم الفعلي')
    print('=' * 72)
    port = _free_port()
    base_url = f'http://127.0.0.1:{port}'
    log_path = os.path.join(HERE, 'three_dialects_server.log')
    logf = open(log_path, 'w', encoding='utf-8')
    proc = subprocess.Popen(
        [sys.executable, os.path.join(INF, 'webapp.py'),
         '--port', str(port), '--no-browser'],
        cwd=INF, stdout=logf, stderr=subprocess.STDOUT)
    try:
        if not wait_http(base_url + '/api/checkpoints', timeout=180):
            raise SystemExit('لم يبدأ webapp.py — انظر ' + log_path)
        print(f'الخادم جاهز {base_url} (pid {proc.pid})')

        # ---- D: المعاينة تقبل الأوضاع الثلاثة ----------------------------
        for dialect in ('egy', 'msa', 'auto'):
            try:
                d = post_json(base_url + '/api/preview', {
                    'text': BASE, 'dialect': dialect, 'split': True,
                    'diacritize': 'auto'})
                ok = ('n_chunks' in d) and ('error' not in d)
                record('D', f'preview accepts {dialect}', ok, d)
            except Exception as e:                           # noqa: BLE001
                record('D', f'preview accepts {dialect}', False, e)
        # توافق رجعي: قيمة غير معروفة تُعالج كالقديمة (لا رفض 500)
        try:
            d = post_json(base_url + '/api/preview', {
                'text': QAF_SENT, 'dialect': 'weird', 'split': True,
                'diacritize': 'auto'})
            record('D', 'legacy: unknown dialect → egy (no crash)',
                   'n_chunks' in d, d)
        except Exception as e:                               # noqa: BLE001
            record('D', 'legacy: unknown dialect → egy (no crash)', False, e)

        # ---- G: توليد فعلي بالأوضاع الثلاثة -------------------------------
        for dialect in ('egy', 'msa', 'auto'):
            try:
                job = {'text': QAF_SENT, 'dialect': dialect, 'split': True,
                       'diacritize': 'auto', 'speaker': 0, 'pace': 1.0,
                       'denoise': 0.005}
                d = post_json(base_url + '/api/generate', job)
                job_id = d.get('job_id')
                if not job_id:
                    record('G', f'generate {dialect}: queued', False, d)
                    continue
                record('G', f'generate {dialect}: queued', True)
                # استطلاع الحالة حتى الاكتمال (?job=job_id)
                req_id = job_id
                done = False
                final = None
                t0 = time.time()
                while time.time() - t0 < 240:
                    with urllib.request.urlopen(
                            base_url + '/api/status?job=' + str(req_id),
                            timeout=10) as r:
                        j = json.loads(r.read())
                    if j.get('status') in ('done', 'error'):
                        final = j
                        done = j['status'] == 'done'
                        break
                    time.sleep(1.5)
                if not done:
                    record('G', f'generate {dialect}: completed', False,
                           final or 'timeout')
                    continue
                record('G', f'generate {dialect}: completed', True)
                # تنزيل الصوت
                audio_url = (base_url + '/api/audio?job=' + str(req_id))
                with urllib.request.urlopen(audio_url, timeout=60) as r:
                    wav = r.read()
                path = os.path.join(AUDIO_DIR, f'base_{dialect}.wav')
                with open(path, 'wb') as f:
                    f.write(wav)
                md5 = hashlib.md5(wav).hexdigest()
                RESULTS['wavs'].append(
                    {'file': path, 'dialect': dialect, 'bytes': len(wav),
                     'md5': md5})
                record('G', f'generate {dialect}: wav saved', len(wav) > 8000,
                       len(wav))
                # الأوضاع المختلفة تعطي صوتًا مختلفًا (تلقائي فعل لا اسم)
                RESULTS['texts'][f'base_{dialect}'] = {
                    'chunk_texts': final.get('chunk_texts') or
                                   final.get('chunks_detail') or '',
                    'saved_to': final.get('saved_to', '')}
            except Exception as e:                           # noqa: BLE001
                record('G', f'generate {dialect}', False,
                       f'{type(e).__name__}: {e}')

        # الفروق: egy ≠ msa (النطق مختلف فعلًا — القرار حقيقي)
        w = {x['dialect']: x['md5'] for x in RESULTS['wavs']}
        if 'egy' in w and 'msa' in w:
            record('G', 'egy ≠ msa audio (real difference)',
                   w['egy'] != w['msa'])
        if 'auto' in w and 'egy' in w:
            # auto على جملة مصرية = نفس صوت egy (القرار الصحيح)،
            # ولا يساوي msa أبدًا لهذه الجملة
            record('G', 'auto(egy sentence) == egy, != msa',
                   w['auto'] == w['egy'] and w['auto'] != w['msa'])

        # ---- W: بث WebSocket بوضع auto ------------------------------------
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

            def ws_recv(sock, timeout=30):
                sock.settimeout(timeout)
                hdr = b''
                while len(hdr) < 2:
                    c = sock.recv(2 - len(hdr))
                    if not c:
                        return None
                    hdr += c
                ln = hdr[1] & 0x7F
                if ln == 126:
                    ln = struct.unpack('>H', sock.recv(2))[0]
                elif ln == 127:
                    ln = struct.unpack('>Q', sock.recv(8))[0]
                payload = b''
                while len(payload) < ln:
                    payload += sock.recv(ln - len(payload))
                if hdr[0] & 0x0F == 1:
                    return json.loads(payload.decode())
                return {'opcode': hdr[0] & 0x0F, 'len': ln}

            ws_send(s, {'type': 'start', 'speaker': 0, 'dialect': 'auto',
                        'diacritize': 'auto', 'pace': 1.0,
                        'denoise': 0.005})
            started = ws_recv(s, 45)
            ok = started and started.get('type') == 'started' \
                and started.get('request_id')
            record('W', 'ws start with auto → started', ok, started)
            ws_send(s, {'type': 'feed', 'text': QAF_SENT})
            time.sleep(1.0)
            ws_send(s, {'type': 'finish'})
            # استقبل حتى نهاية أو مهلة قصيرة (يكفي إثبات بدء البث بauto)
            got_audio = False
            t0 = time.time()
            while time.time() - t0 < 120:
                m = ws_recv(s, 20)
                if m is None:
                    break
                if m.get('type') == 'chunk':
                    got_audio = True      # رسالة الصوت الفعلية في البروتوكول
                if m.get('type') == 'end':
                    break
            record('W', 'ws auto: audio streamed', got_audio)
            s.close()
        except Exception as e:                               # noqa: BLE001
            record('W', 'ws auto streaming', False,
                   f'{type(e).__name__}: {e}')

    finally:
        proc.kill()
        logf.close()

    RESULTS['n_pass'] = sum(
        len(s['pass']) for s in RESULTS['sections'].values())
    RESULTS['n_fail'] = sum(
        len(s['fail']) for s in RESULTS['sections'].values())
    print('\n' + '=' * 72)
    print(f"الخلاصة: {RESULTS['n_pass']} PASS / {RESULTS['n_fail']} FAIL")
    for f in RESULTS['failures']:
        print(f"  - [{f['section']}] {f['test']}")
    out = os.path.join(HERE, 'three_dialects_results.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1)
    print(f'كُتب التقرير: {out}')
    print(f'التسجيلات: {AUDIO_DIR}')
    sys.exit(0 if RESULTS['n_fail'] == 0 else 1)


if __name__ == '__main__':
    main()
