// Keeps the last good copy of the site so charting works without a signal. Always tries the network first.
const C = 'aj-site';
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || !(u.origin === location.origin || u.hostname.endsWith('gstatic.com') || u.hostname === 'fonts.googleapis.com')) return;
  e.respondWith(fetch(e.request).then(r => {
    if (r.ok) { const k = r.clone(); caches.open(C).then(c => c.put(e.request, k)); }
    return r;
  }).catch(async x => { const h = await caches.match(e.request); if (h) return h; throw x; }));
});
