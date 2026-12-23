// Runs on the couch page only: hands its commands to the extension.
if (location.port === '8766') {
  const back = m => window.postMessage({couch: 'extension', ...m}, location.origin);
  addEventListener('message', async e => {
    if (e.source !== window || e.origin !== location.origin || e.data?.couch !== 'page') return;
    if (e.data.hello) return back({});
    try { const r = await chrome.runtime.sendMessage(e.data); if (r?.mode) back(r); } catch {}
  });
  back({});
}
