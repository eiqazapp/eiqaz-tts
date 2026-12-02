/**
 * sw.js — Service Worker خفيف لنسخة الهاتف
 * ===========================================================================
 * المقصود: تمكين «تثبيت التطبيق» على الشاشة الرئيسية وفتحه بواجهة
 * مستقلة + إتاحة الواجهة نفسها (الهيكل) عند فقد الخادم مؤقتًا.
 *
 * حدود صادقة (موثقة في mobile/README.md):
 *  - النماذج (ONNX/WASM — عشرات الميغابايت) لا تُخزَّن هنا إطلاقًا:
 *    يحفظها كاش HTTP الخاص بالمتصفح ليوم كامل (ترويسات serve.py)، وهو
 *    الأنسب لحجمها. هذا يعني أن «الأوفلاين الكامل» يتطلب خادمك يعمل
 *    على الحاسوب — الواجهة فقط هي التي تبقى متاحة هنا.
 *  - التسجيل يعمل فقط في سياق آمن (https أو localhost): على HTTP عبر
 *    عنوان IP من الهاتف يتخطاه app.js بهدوء — استخدم --https.
 */
const CACHE = 'eiqaz-mobile-shell-v1';
const SHELL = [
  './',
  './index.html',
  './app.js',
  './icon.svg',
  './manifest.webmanifest',
];

self.addEventListener('install', (ev) => {
  ev.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    // best-effort: أي ملف يفشل لا يمنع التثبيت
    await Promise.allSettled(SHELL.map(u => cache.add(u)));
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', (ev) => {
  ev.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter(k => k !== CACHE)
      .map(k => caches.delete(k)));
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', (ev) => {
  const url = new URL(ev.request.url);
  // لا نتدخل إطلاقًا في النماذج/المكتبات المشتركة من web-exp —
  // كاش HTTP المتصفح (max-age=86400 من serve.py) هو المسؤول عنها.
  if (url.pathname.includes('/web-exp/')) return;
  // نفس النطاق فقط
  if (url.origin !== self.location.origin) return;

  // شبكة أولًا ثم كاش (كي تصلك تحديثات app.js فورًا عند توفر الخادم)
  ev.respondWith((async () => {
    try {
      const resp = await fetch(ev.request);
      if (resp.ok && ev.request.method === 'GET') {
        const cache = await caches.open(CACHE);
        cache.put(ev.request, resp.clone()).catch(() => {});
      }
      return resp;
    } catch (e) {
      const cached = await caches.match(ev.request, { ignoreSearch: true });
      if (cached) return cached;
      const shell = await caches.match('./index.html');
      if (shell) return shell;
      return new Response('غير متصل — واجهة الهاتف تحتاج الخادم'
        + ' على الحاسوب (راجع mobile/README.md)', {
        status: 503,
        headers: { 'Content-Type': 'text/plain; charset=utf-8' },
      });
    }
  })());
});
