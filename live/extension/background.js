const COUCH = 'http://localhost:8766/';
// The web page used most recently, never the couch page itself.
async function target() {
  const tabs = await chrome.tabs.query({url: ['http://*/*', 'https://*/*']});
  return tabs.filter(t => !t.url.startsWith(COUCH)).sort((a, b) => b.lastAccessed - a.lastAccessed)[0];
}
async function run(m) {
  const tab = await target();
  if (!tab) return {};
  if (m.cmd === 'h') return chrome.tabs.goBack(tab.id).then(() => ({}), () => ({}));
  if (m.cmd === 'l') return chrome.tabs.goForward(tab.id).then(() => ({}), () => ({}));
  const there = await chrome.tabs.sendMessage(tab.id, m, {frameId: 0}).catch(() => null);
  if (there) return there;
  await chrome.scripting.executeScript({target: {tabId: tab.id}, files: ['nav.js']});  // first command on this page
  return chrome.tabs.sendMessage(tab.id, m, {frameId: 0});
}
let queue = Promise.resolve();  // keep taps in order
chrome.runtime.onMessage.addListener((m, sender, reply) => {
  if (!sender.url?.startsWith(COUCH)) return;
  queue = queue.then(() => run(m)).then(reply, () => reply({}));
  return true;
});
