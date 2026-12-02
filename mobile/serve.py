#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
serve.py — خادم نسخة الهاتف (mobile) — إيقاز TTS على ONNX داخل المتصفح
======================================================================
خادم الشبكة المحلية المخصص لواجهة الهاتف: يخدم من **جذر المستودع** كي
تصل واجهة الهاتف (mobile/) إلى النماذج والمكتبات المشتركة في web-exp/
بمسارات نسبية، مع ترويسات عزل المصدر (خيوط WASM المتعددة) وكاش ذكي
للنماذج (يوم كامل) — نفس سلوك web-exp/serve.py المختبر.

    python mobile/serve.py                ← http://<IP>:8779/mobile/
    python mobile/serve.py --port 9000    REM منفذ مختلف
    python mobile/serve.py --https        REM شهادة محلية لتجربة WebGPU/التثبيت
    python mobile/serve.py --host 127.0.0.1   REM جهازك فقط (لا هاتف)

مبني بمكتبات بايثون المدمجة فقط (يعمل على Windows بلا أي تثبيت).
إيقاف الخادم: Ctrl+C في نافذة الطرفية.
"""
import argparse
import os
import socket
import ssl
import subprocess
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        # طباعة فورية للبانر حتى داخل أنابيب Git Bash/mintty
        _stream.reconfigure(encoding='utf-8', errors='replace',
                             line_buffering=True)
    except Exception:
        pass

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                    # جذر المستودع

MIME = {
    '.wasm': 'application/wasm',
    '.mjs': 'text/javascript',
    '.js': 'text/javascript',
    '.json': 'application/json',
    '.onnx': 'application/octet-stream',
    '.html': 'text/html; charset=utf-8',
    '.css': 'text/css',
    '.wav': 'audio/wav',
    '.png': 'image/png',
    '.svg': 'image/svg+xml',
    '.webmanifest': 'application/manifest+json',
}


class Handler(SimpleHTTPRequestHandler):

    def do_GET(self):
        p = self.path.split('?', 1)[0]
        # إسكات favicon.ico (يطلبه المتصفح تلقائيًا)
        if p == '/favicon.ico':
            self.send_response(204)
            self.end_headers()
            return
        # الجذر ← واجهة الهاتف مباشرة
        if p in ('/', '/index.html'):
            self.send_response(302)
            self.send_header('Location', '/mobile/')
            self.end_headers()
            return
        return super().do_GET()

    def end_headers(self):
        # عزل المصدر — يفعّل SharedArrayBuffer (خيوط WASM المتعددة)
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        # كاش ذكي: النماذج/WASM/vendor ليوم كامل كي لا يعيد الهاتف تنزيل
        # عشرات الميغابايت في كل زيارة، بينما app.js وHTML بلا كاش
        # فتصلك أي تعديلات لاحقة فورًا.
        try:
            _p = self.path.split('?', 1)[0]
            _heavy = (_p.lower().endswith(('.onnx', '.wasm', '.mjs',
                                            '.woff2', '.data'))
                      or _p.startswith('/vendor/') or _p.startswith('/models/')
                      or '/web-exp/models/' in _p
                      or '/web-exp/vendor/' in _p)
            self.send_header('Cache-Control',
                             'public, max-age=86400' if _heavy else 'no-cache')
        except Exception:
            self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def guess_type(self, path):
        ext = os.path.splitext(path)[1].lower()
        if ext in MIME:
            return MIME[ext]
        return super().guess_type(path)

    def log_message(self, fmt, *args):                 # noqa: N802
        sys.stdout.write('  %s - %s\n' % (self.address_string(), fmt % args))
        sys.stdout.flush()


def lan_ip():
    """عنوان IP الفعلي للحاسوب على الشبكة (مهّرب من ترتيب الواجهات)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 80))          # لا يُرسل شيئًا فعليًا
        ip = s.getsockname()[0]
    except Exception:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip


def ensure_cert(cert, key):
    """توليد شهادة محلية موقّعة ذاتيًا عبر openssl إن توفر (خيار --https)."""
    if os.path.exists(cert) and os.path.exists(key):
        return True
    cert_dir = os.path.dirname(os.path.abspath(cert))
    os.makedirs(cert_dir, exist_ok=True)
    print(f'[https] توليد شهادة محلية: {cert}')
    ip = lan_ip()
    cmd = ['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes',
           '-keyout', key, '-out', cert, '-days', '825',
           '-subj', '/CN=eiqaz-mobile-local',
           '-addext', f'subjectAltName=IP:{ip},IP:127.0.0.1,DNS:localhost']
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        if r.returncode == 0:
            return True
        print('[https] فشل openssl:', r.stderr.strip()[-300:])
    except FileNotFoundError:
        print('[https] openssl غير موجود في PATH.')
    except Exception as e:                              # noqa: BLE001
        print('[https] فشل التوليد:', e)
    return False


def main():
    ap = argparse.ArgumentParser(description='خادم نسخة الهاتف لإيقاز (LAN/HTTPS)')
    ap.add_argument('--host', default='0.0.0.0',
                    help='العنوان (افتراضي 0.0.0.0 — كل الواجهات، للهاتف)')
    ap.add_argument('--port', type=int, default=8779)
    ap.add_argument('--https', action='store_true',
                    help='تشغيل HTTPS (مطلوب لWebGPU والتثبيت كتطبيق من الهاتف)')
    ap.add_argument('--cert', default=os.path.join(HERE, 'cert', 'local.pem'))
    ap.add_argument('--key', default=os.path.join(HERE, 'cert', 'local.key'))
    args = ap.parse_args()

    # نخدم من جذر المستودع: mobile/ و web-exp/ (النماذج والمكتبات) معًا
    os.chdir(ROOT)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)

    scheme = 'http'
    if args.https:
        ok = ensure_cert(args.cert, args.key)
        if not ok:
            print('[https] تعذر تجهيز الشهادة — أكمل عبر HTTP أو ثبّت openssl'
                  ' أو استخدم mkcert (انظر mobile/README.md).')
            sys.exit(1)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(args.cert, args.key)
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
        scheme = 'https'

    ip = lan_ip()
    print('=' * 62)
    print('  إيقاز TTS — نسخة الهاتف (ONNX داخل المتصفح)')
    print('=' * 62)
    print(f'  من الحاسوب   : {scheme}://localhost:{args.port}/mobile/')
    if args.host == '0.0.0.0':
        print(f'  من الهاتف    : {scheme}://{ip}:{args.port}/mobile/')
        print('                (الهاتف على نفس شبكة Wi-Fi)')
        print(f'  عنوان IP للحاسوب: {ip}  (ipconfig في Windows للتأكد)')
    if args.https:
        print('  HTTPS بشهادة محلية — المتصفح سيعرض تحذيرًا أول مرة')
        print('  (قبول الشهادة على الهاتف: mobile/README.md قسم HTTPS)')
    print('  إيقاف الخادم: Ctrl+C')
    print('=' * 62)
    if not args.https:
        print('  ملاحظة: لتجربة WebGPU من الهاتف وتثبيته كتطبيق: --https')
    models_dir = os.path.join(ROOT, 'web-exp', 'models')
    if not os.path.isfile(os.path.join(models_dir, 'manifest.json')):
        print('  ⚠ لا يوجد web-exp/models/manifest.json — ابنِ النماذج أولًا:')
        print('      mobile\\build_mobile.bat   (أو inference\\onnx\\build_models.bat)')
        print('=' * 62)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('\n[serve] أُوقف الخادم.')


if __name__ == '__main__':
    main()
