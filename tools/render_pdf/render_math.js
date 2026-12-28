// Usage: node render_math.js input.json output.json
// input.json: {"math": [{"tex": "...", "display": false}, ...]}
// output.json: {"css": "...", "results": [{"html": "...", "error": null}, ...]}
const fs = require('fs');
const path = require('path');
const {mathjax} = require('mathjax-full/js/mathjax.js');
const {TeX} = require('mathjax-full/js/input/tex.js');
const {CHTML} = require('mathjax-full/js/output/chtml.js');
const {liteAdaptor} = require('mathjax-full/js/adaptors/liteAdaptor.js');
const {RegisterHTMLHandler} = require('mathjax-full/js/handlers/html.js');
const {AllPackages} = require('mathjax-full/js/input/tex/AllPackages.js');

const [, , inFile, outFile] = process.argv;
const data = JSON.parse(fs.readFileSync(inFile, 'utf8'));
const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const tex = new TeX({packages: AllPackages});
const chtml = new CHTML({fontURL: 'fonts'});
const html = mathjax.document('', {InputJax: tex, OutputJax: chtml});

const results = [];
let nerr = 0;
const errors = [];
for (const item of data.math) {
  try {
    const node = html.convert(item.tex, {display: !!item.display});
    let out = adaptor.outerHTML(node);
    results.push({html: out, error: null});
  } catch (e) {
    nerr++;
    const msg = (e && e.message) ? e.message : String(e);
    if (errors.length < 40) errors.push({tex: item.tex.slice(0, 200), err: msg.slice(0, 200)});
    // fallback: show raw TeX in an error span
    const esc = item.tex.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
    results.push({html: '<span class="math-error">' + esc + '</span>', error: msg});
  }
}
const css = adaptor.textContent(chtml.styleSheet(html));
fs.writeFileSync(outFile, JSON.stringify({css, results, nerr, errors}));
console.error(`rendered ${data.math.length} math items, ${nerr} errors`);
if (errors.length) console.error(JSON.stringify(errors, null, 1).slice(0, 4000));
