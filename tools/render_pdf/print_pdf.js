// Usage: node print_pdf.js <html-file-url> <output-pdf> [title]
const fs = require('fs');
const {spawn} = require('child_process');
const http = require('http');
const path = require('path');

const [, , htmlUrl, outPdf] = process.argv;
const port = 9400 + Math.floor(Math.random() * 400);
const buildDir = process.env.D2L_PDF_BUILD || '/tmp/d2l-pdf-build';
const profile = path.join(buildDir, `chrome-prof-${process.pid}`);
const chromeBin = process.env.CHROME_BIN || 'google-chrome';

function getJson(path) {
  return new Promise((resolve, reject) => {
    http.get({host: '127.0.0.1', port, path}, res => {
      let b = ''; res.on('data', d => b += d); res.on('end', () => {
        try { resolve(JSON.parse(b)); } catch (e) { reject(e); }
      });
    }).on('error', reject);
  });
}
function putJson(path) {
  return new Promise((resolve, reject) => {
    const req = http.request({host: '127.0.0.1', port, path, method: 'PUT'}, res => {
      let b = ''; res.on('data', d => b += d); res.on('end', () => {
        try { resolve(JSON.parse(b)); } catch (e) { reject(e); }
      });
    });
    req.on('error', reject); req.end();
  });
}
const sleep = ms => new Promise(r => setTimeout(r, ms));

(async () => {
  const chromeArgs = [
    '--headless=new', '--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage',
    '--allow-file-access-from-files', '--no-first-run', '--no-default-browser-check',
    '--disable-extensions', '--hide-scrollbars', '--mute-audio',
    `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, 'about:blank'
  ];
  const chrome = spawn(chromeBin, chromeArgs, {stdio: ['ignore', 'ignore', 'pipe']});
  let stderr = '';
  chrome.stderr.on('data', d => { stderr += d.toString(); });
  let target = null;
  for (let i = 0; i < 100; i++) {
    try {
      await getJson('/json/version');
      target = await putJson('/json/new?about:blank');
      break;
    } catch (e) { await sleep(100); }
  }
  if (!target) { console.error('Chrome did not start:', stderr.slice(-2000)); chrome.kill(); process.exit(1); }
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  let nextId = 1;
  const pending = new Map();
  const waiters = [];
  ws.onmessage = ev => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const {resolve, reject} = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(JSON.stringify(msg.error)));
      else resolve(msg.result);
    } else if (msg.method) {
      for (let i = waiters.length - 1; i >= 0; i--) {
        if (waiters[i].method === msg.method) {
          const w = waiters.splice(i, 1)[0];
          w.resolve(msg.params);
        }
      }
    }
  };
  function send(method, params = {}) {
    const id = nextId++;
    return new Promise((resolve, reject) => {
      pending.set(id, {resolve, reject});
      ws.send(JSON.stringify({id, method, params}));
    });
  }
  function waitEvent(method) {
    return new Promise(resolve => waiters.push({method, resolve}));
  }
  await send('Page.enable');
  await send('Runtime.enable');
  const loaded = waitEvent('Page.loadEventFired');
  const t0 = Date.now();
  await send('Page.navigate', {url: htmlUrl});
  await loaded;
  console.error(`loaded page in ${Date.now() - t0}ms`);
  // Wait for fonts, images, and layout
  const waitRes = await send('Runtime.evaluate', {
    expression: `(async () => {
      await document.fonts.ready;
      const imgs = Array.from(document.images);
      await Promise.all(imgs.map(img => img.complete ? Promise.resolve() : new Promise(r => { img.onload = r; img.onerror = r; setTimeout(r, 10000); })));
      await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
      return {images: imgs.length, fonts: document.fonts.size, title: document.title,
              mjx: document.querySelectorAll('mjx-container').length};
    })()`,
    awaitPromise: true, returnByValue: true
  });
  console.error('page ready:', JSON.stringify(waitRes.result && waitRes.result.value));
  const ovRes = await send('Runtime.evaluate', {
    expression: `(() => {
      const main = document.querySelector('main');
      if (!main) return {count: 0, items: []};
      const mr = main.getBoundingClientRect();
      const items = [];
      for (const el of main.querySelectorAll('.math-display, pre, table, img, figure, p[align="right"]')) {
        const r = el.getBoundingClientRect();
        if (r.width === 0 && r.height === 0) continue;
        const overR = r.right - mr.right, overL = mr.left - r.left;
        if (overR > 1.5 || overL > 1.5) {
          items.push({tag: el.tagName, cls: String(el.className).slice(0,30),
            overR: Math.round(overR), overL: Math.round(overL),
            sw: el.scrollWidth, cw: el.clientWidth,
            txt: (el.textContent || '').replace(/\s+/g, ' ').slice(0, 50)});
        }
      }
      return {count: items.length, items: items.slice(0, 25)};
    })()`,
    returnByValue: true
  });
  console.error('overflow check:', JSON.stringify(ovRes.result && ovRes.result.value));
  const pdfParams = {
    printBackground: true,
    preferCSSPageSize: true,
    displayHeaderFooter: false,
    generateTaggedPDF: true,
    generateDocumentOutline: true,
    marginTop: 0, marginBottom: 0, marginLeft: 0, marginRight: 0,
    transferMode: 'ReturnAsBase64'
  };
  const t1 = Date.now();
  const res = await send('Page.printToPDF', pdfParams);
  const buf = Buffer.from(res.data, 'base64');
  fs.writeFileSync(outPdf, buf);
  console.error(`printed ${outPdf} (${(buf.length/1024/1024).toFixed(1)} MB) in ${Date.now() - t1}ms`);
  try { await send('Browser.close'); } catch (e) {}
  ws.close();
  chrome.kill('SIGKILL');
  process.exit(0);
})().catch(err => { console.error('ERROR', err); process.exit(1); });
