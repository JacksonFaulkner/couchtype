// Runs in the page being browsed: scrolling, link labels, search bar.
if (!window.__couch) {
  window.__couch = true;
  const KEYS = 'atnmuhil', OPEN = 'a[href],button,input:not([type=hidden]),textarea,select,summary,[role=button],[role=link],[contenteditable=true]';
  let labels = [], box = null, field = null, waiting = null;
  const make = (css, text = '') => {
    const d = document.createElement('div'); d.textContent = text;
    d.style.cssText = 'all:initial;position:fixed;z-index:2147483647;font:bold 15px ui-monospace,Menlo,monospace;color:#1d1f21;background:#ffd84d;border:1px solid #8a5a00;border-radius:4px;padding:1px 5px;white-space:pre-wrap;' + css;
    document.documentElement.append(d); return d;
  };
  const clean = () => { labels.forEach(l => l.tag.remove()); labels = []; box?.remove(); box = null; waiting?.tag.remove(); waiting = null; };
  const bar = t => { box ??= make('left:50%;top:30%;transform:translateX(-50%);font-size:28px;padding:14px 22px;min-width:40%'); box.textContent = t; };
  const seen = el => {
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4 || r.bottom < 0 || r.right < 0 || r.top > innerHeight || r.left > innerWidth) return null;
    const x = Math.min(Math.max(r.left + r.width / 2, 1), innerWidth - 2), y = Math.min(Math.max(r.top + r.height / 2, 1), innerHeight - 2);
    const top = document.elementFromPoint(x, y);
    return top && (el.contains(top) || top.contains(el)) ? r : null;
  };
  const editable = el => el.isContentEditable || el.matches('textarea,input:not([type=button],[type=submit],[type=reset],[type=checkbox],[type=radio],[type=file],[type=image],[type=range],[type=color])');
  const link = () => {
    clean();
    const found = [...document.querySelectorAll(OPEN)].map(el => [el, seen(el)]).filter(([, r]) => r).slice(0, 64);
    labels = found.map(([el, r], i) => {
      const name = KEYS[i % 8] + KEYS[i >> 3];  // neighbours differ in the first letter
      return {el, name, tag: make(`left:${Math.max(r.left, 0)}px;top:${Math.max(r.top, 0)}px`, name)};
    });
  };
  const open = name => {
    const el = labels.find(l => l.name === name)?.el;
    clean();
    if (!el?.isConnected) return {};
    if (editable(el)) { el.focus(); field = el; bar('Type, then hold still'); return {mode: 'type'}; }
    if (el.matches('a[href]') && /^https?:/.test(el.href)) {
      if (el.target && el.target !== '_self') location.href = el.href; else el.click();
      return {};
    }
    const r = el.getBoundingClientRect();  // a button can buy, send or delete: ask first
    waiting = {el, tag: make(`left:${Math.max(r.left, 0)}px;top:${Math.max(r.top - 30, 0)}px;background:#fff`, 'space = press this, any other key = no')};
    return {};
  };
  const enter = text => {
    const el = field; field = null; clean();
    if (!el) { location.href = 'https://www.google.com/search?q=' + encodeURIComponent(text); return; }
    if (!el.isConnected) return;
    el.focus();
    document.execCommand('insertText', false, text);  // fires the events page scripts listen for
  };
  const scroll = y => {
    let el = document.elementFromPoint(innerWidth / 2, innerHeight / 2);
    while (el && el !== document.body && el !== document.documentElement && !(el.scrollHeight > el.clientHeight + 20 && /auto|scroll/.test(getComputedStyle(el).overflowY))) el = el.parentElement;
    (el && el !== document.body && el !== document.documentElement ? el : window).scrollBy({top: y, behavior: 'smooth'});
  };
  chrome.runtime.onMessage.addListener((m, _, reply) => {
    let out = {};
    if (waiting && m.cmd !== ' ') clean();  // any other key means no, then does its own job
    if ('text' in m) { if (box) bar(m.text || (field ? 'Type, then hold still' : 'Search: ')); }
    else if (waiting && m.cmd === ' ') { const {el} = waiting; clean(); el.click(); }
    else if (m.cmd === 'j') scroll(innerHeight * .35);
    else if (m.cmd === 'k') scroll(-innerHeight * .35);
    else if (m.cmd === ' ') scroll(innerHeight * .85);
    else if (m.cmd === 'f') link();
    else if (m.cmd === 'o') { clean(); field = null; bar('Search: '); }
    else if (m.cmd === 'cancel') { clean(); field = null; }
    else if (m.cmd?.startsWith('first:')) labels.forEach(l => { l.tag.hidden = false; if (l.name[0] !== m.cmd[6]) l.tag.style.display = 'none'; });
    else if (m.cmd?.startsWith('pick:')) out = open(m.cmd.slice(5));
    else if (m.cmd?.startsWith('enter:')) enter(m.cmd.slice(6));
    reply({ok: 1, ...out});
  });
}
