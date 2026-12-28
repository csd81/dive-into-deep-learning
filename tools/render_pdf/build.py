#!/usr/bin/env python3
import os, re, sys, json, html, base64, subprocess, hashlib, time, urllib.parse
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
BUILD = Path(os.environ.get('D2L_PDF_BUILD', '/tmp/d2l-pdf-build'))
HTMLDIR = BUILD / 'html'
OUTDIR = REPO / 'pdf'
HTMLDIR.mkdir(parents=True, exist_ok=True)
OUTDIR.mkdir(parents=True, exist_ok=True)

def ensure_mathjax():
    if not (BUILD / 'node_modules' / 'mathjax-full' / 'package.json').exists():
        print('Installing mathjax-full into', BUILD, '...')
        subprocess.run(
            ['npm', 'install', '--prefix', str(BUILD), '--no-audit', '--no-fund',
             'mathjax-full@3.2.2'],
            check=True,
        )
    env = os.environ.copy()
    npre = str(BUILD / 'node_modules')
    env['NODE_PATH'] = npre + (os.pathsep + env['NODE_PATH'] if env.get('NODE_PATH') else '')
    env.setdefault('D2L_PDF_BUILD', str(BUILD))
    return env

PANDOC = ['pandoc', '-f', 'gfm+tex_math_dollars+smart', '-t', 'html', '--mathjax', '--no-highlight', '--wrap=none']

BOOKS = [
    {'dir': 'book 1 basics', 'num': 1, 'title': 'Basics', 'out': 'book1-basics.pdf'},
    {'dir': 'book 2 advanced', 'num': 2, 'title': 'Advanced', 'out': 'book2-advanced.pdf'},
    {'dir': 'book 3 language models', 'num': 3, 'title': 'Language Models', 'out': 'book3-language-models.pdf'},
    {'dir': 'book 4 math', 'num': 4, 'title': 'Mathematics for Deep Learning', 'out': 'book4-mathematics.pdf'},
]
SKIP_FILES = {'13_references.md'}

def order_key(path):
    name = path.name
    m = re.match(r'^(\d+)_(.+?)\.md$', name)
    if not m:
        return (999, 999, name)
    num = int(m.group(1))
    rest = m.group(2)
    mp = re.match(r'^(.+?)-(\d+)-(.+)$', rest)
    if mp:
        return (num, int(mp.group(2)), name)
    return (num, 0, name)

def _fix_table_math_pipes(m):
    # Replace pipes inside math on a GFM table row so they do not split cells.
    m = re.sub(r'\\+\|', lambda mm: '\\Vert ', m)
    m = m.replace('|', '\\vert ')
    return m

def _fix_table_row(line):
    out = []
    i = 0; L = len(line)
    in_math = False; buf = []
    while i < L:
        c = line[i]
        if not in_math:
            if c == '\\' and i + 1 < L:
                out.append(line[i:i + 2]); i += 2; continue
            if c == '$':
                in_math = True; out.append(c); i += 1; continue
            out.append(c); i += 1; continue
        else:
            if c == '$':
                # count preceding backslashes in buf to see whether escaped
                bs = 0
                k = len(buf) - 1
                while k >= 0 and buf[k] == '\\':
                    bs += 1; k -= 1
                if bs % 2 == 0:
                    out.append(_fix_table_math_pipes(''.join(buf)).rstrip())
                    buf = []
                    out.append(c); in_math = False; i += 1; continue
            buf.append(c); i += 1
    if buf:
        out.append(''.join(buf))
    return ''.join(out)

def collapse_display_math_newlines(md_text):
    # Collapse newlines inside $$...$$ so markdown list markers at the start of
    # a continuation line (e.g. "+ ...") do not break the display math.
    lines = md_text.splitlines(keepends=True)
    fence = None
    protected = []  # list of (start, end) spans protected from math scanning
    pos = 0
    for line in lines:
        st = line.lstrip()
        if fence is None and (st.startswith('```') or st.startswith('~~~')):
            fence = st[:3]
            protected.append((pos, pos + len(line)))
        elif fence is not None:
            protected.append((pos, pos + len(line)))
            if st.startswith(fence):
                fence = None
        pos += len(line)
    # also protect inline code spans outside fenced blocks
    if not protected:
        masked = md_text
    else:
        # build mask string same length: protected chars replaced by \x00
        chars = list(md_text)
        for a, b in protected:
            for k in range(a, min(b, len(chars))):
                if chars[k] != '\n':
                    chars[k] = '\x00'
        masked = ''.join(chars)
    for m in re.finditer(r'`+[^`\n]*`+', masked):
        protected.append((m.start(), m.end()))
    # merge protected spans
    protected.sort()
    merged = []
    for a, b in protected:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    def is_protected(k):
        for a, b in merged:
            if a <= k < b:
                return True
            if a > k:
                return False
        return False

    out = []
    i = 0; L = len(md_text); in_display = False
    while i < L:
        if not in_display and md_text[i:i + 2] == '$$' and not is_protected(i) and not (i > 0 and md_text[i - 1] == '\\'):
            in_display = True
            out.append('$$'); i += 2; continue
        if in_display:
            if md_text[i:i + 2] == '$$' and not is_protected(i):
                in_display = False
                out.append('$$'); i += 2; continue
            if md_text[i] == '\n':
                out.append(' '); i += 1; continue
            if md_text[i] == '\r':
                i += 1; continue
            out.append(md_text[i]); i += 1; continue
        out.append(md_text[i]); i += 1
    return ''.join(out)

def collapse_inline_math_newlines(md_text):
    # Join lines inside multiline $...$ math so continuation lines that start
    # with markdown list/block markers do not break the expression.
    lines = md_text.splitlines(keepends=True)
    fence = None
    protected = []
    pos = 0
    for line in lines:
        st = line.lstrip()
        if fence is None and (st.startswith('```') or st.startswith('~~~')):
            fence = st[:3]; protected.append((pos, pos + len(line)))
        elif fence is not None:
            protected.append((pos, pos + len(line)))
            if st.startswith(fence):
                fence = None
        pos += len(line)
    chars = list(md_text)
    for a, b in protected:
        for k in range(a, min(b, len(chars))):
            if chars[k] != '\n':
                chars[k] = '\x00'
    masked = ''.join(chars)
    for m in re.finditer(r'`+[^`\n]*`+', masked):
        protected.append((m.start(), m.end()))
    protected.sort()
    merged = []
    for a, b in protected:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    def is_protected(k):
        for a, b in merged:
            if a <= k < b:
                return True
            if a > k:
                return False
        return False

    out = []
    i = 0; L = len(md_text); in_inline = False
    while i < L:
        # copy display math blocks untouched
        if md_text[i:i + 2] == '$$' and not is_protected(i) and not in_inline:
            j = md_text.find('$$', i + 2)
            if j < 0:
                out.append(md_text[i:]); break
            out.append(md_text[i:j + 2]); i = j + 2; continue
        c = md_text[i]
        if c == '\\' and i + 1 < L:
            out.append(md_text[i:i + 2]); i += 2; continue
        if c == '$' and not is_protected(i):
            in_inline = not in_inline
            out.append(c); i += 1; continue
        if in_inline and c == '\n':
            # stop at a paragraph break (guards against stray currency $)
            k = i + 1
            while k < L and md_text[k] in ' \t':
                k += 1
            if k < L and md_text[k] == '\n':
                in_inline = False
                out.append('\n'); i += 1; continue
            out.append(' '); i += 1; continue
        if not in_inline and c == '\n':
            out.append(c); i += 1; continue
        out.append(c); i += 1
    return ''.join(out)

def protect_table_math_pipes(md_text):
    out = []
    fence = None
    for line in md_text.splitlines(keepends=True):
        st = line.lstrip()
        if fence is None and (st.startswith('```') or st.startswith('~~~')):
            fence = st[:3]; out.append(line); continue
        if fence is not None:
            if st.startswith(fence):
                fence = None
            out.append(line); continue
        if st.startswith('|') and '$' in line:
            line = _fix_table_row(line)
        out.append(line)
    return ''.join(out)

def read_markdown(path):
    # Repair control characters that crept into one source file when escape
    # sequences like \\alpha, \\beta, \\frac, \\right were interpreted.
    t = path.read_text(encoding='utf-8')
    t = t.replace('\x07', '\\a').replace('\x08', '\\b').replace('\x0b', '\\v').replace('\x0c', '\\f')
    t = t.replace('p^k\night]', 'p^k\\right]')
    t = t.replace('\\\\$', '@@DLR@@')
    t = collapse_display_math_newlines(t)
    t = collapse_inline_math_newlines(t)
    t = protect_table_math_pipes(t)
    return t

def run_pandoc_file(path):
    r = subprocess.run(PANDOC + [str(path)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'pandoc failed on {path}: {r.stderr[:500]}')
    return r.stdout

def run_pandoc_text(text):
    r = subprocess.run(PANDOC, input=text, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'pandoc failed on text: {r.stderr[:500]}')
    return r.stdout

# ---------- book/file planning ----------
files_by_book = {}
file_meta = {}  # path -> dict(book index, prefix, order)
for bi, b in enumerate(BOOKS):
    paths = sorted((REPO / b['dir']).glob('*.md'), key=order_key)
    paths = [p for p in paths if p.name not in SKIP_FILES]
    files_by_book[bi] = paths
    for idx, p in enumerate(paths):
        prefix = f's{idx:02d}-'
        file_meta[p] = {'book': bi, 'prefix': prefix, 'idx': idx}

basename_to_path = {}
for p in file_meta:
    basename_to_path.setdefault(p.name, []).append(p)

# ---------- math preprocessing ----------
ASCII_PUNCT = set('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~')

def github_math_to_tex(t):
    out = []
    i, L = 0, len(t)
    while i < L:
        if t[i] != '\\':
            out.append(t[i]); i += 1; continue
        j = i
        while j < L and t[j] == '\\':
            j += 1
        n = j - i
        c = t[j] if j < L else None
        if n == 1:
            if c in ('_', '[', ']'):
                out.append(c); i = j + 1
            else:
                out.append('\\'); i = j
        else:
            if c == '\n':
                out.append('\\\\'); i = j + 1
            elif c is not None and (c in (' ', '\t') or c.isdigit()):
                if n == 2:
                    out.append('\\\\')
                else:
                    out.append('\\' * ((n + 1) // 2))
                i = j + 1
            elif c is not None and c in ASCII_PUNCT:
                out.append('\\' * (n // 2) + c); i = j + 1
            else:
                out.append('\\' * ((n + 1) // 2)); i = j
    return ''.join(out)

def clean_math_span(content):
    # content includes \( ... \) or \[ ... \] wrappers from pandoc
    m = re.match(r'^\s*\\[\(\[](.*?)\\[\)\]]\s*$', content, re.S)
    if m:
        content = m.group(1)
    content = html.unescape(content)
    tex = github_math_to_tex(content)
    return tex.replace('@@DLR@@', '\\$')

# ---------- markdown image extraction for captions ----------
def extract_markdown_images(md_text):
    # Remove HTML comments, fenced code blocks, and inline code so only real
    # markdown images remain. Captions may span multiple lines and contain
    # nested brackets (e.g. markdown links or math).
    text = re.sub(r'<!--.*?-->', '', md_text, flags=re.S)
    out = []
    fence = None
    for line in text.splitlines(keepends=True):
        st = line.lstrip()
        if fence is None and (st.startswith('```') or st.startswith('~~~')):
            fence = st[:3]; out.append('\n'); continue
        if fence is not None:
            if st.startswith(fence):
                fence = None
            out.append('\n'); continue
        out.append(line)
    text = ''.join(out)
    text = re.sub(r'`+[^`\n]*`+', lambda m: ' ' * len(m.group(0)), text)
    res = []
    i = 0
    while True:
        k = text.find('![', i)
        if k < 0:
            break
        j = k + 1; depth = 0; found = False
        while j < len(text):
            c = text[j]
            if c == '\\':
                j += 2; continue
            if c == '[':
                depth += 1
            elif c == ']':
                depth -= 1
                if depth == 0:
                    found = True; break
            j += 1
        if not found or j + 1 >= len(text) or text[j + 1] != '(':
            i = k + 2; continue
        end = text.find(')', j + 2)
        if end < 0:
            i = j + 2; continue
        caption = text[k + 2:j]
        urlpart = text[j + 2:end].strip()
        url = urlpart.split()[0] if urlpart else ''
        res.append((caption, url))
        i = end + 1
    return res

IMG_TAG_RE = re.compile(r'<img\b[^>]*?/?>', re.S)
SRC_RE = re.compile(r'src="([^"]*)"')
CAP_CACHE = {}

def caption_html(cap_md):
    if cap_md in CAP_CACHE:
        return CAP_CACHE[cap_md]
    h = run_pandoc_text(cap_md).strip()
    h = re.sub(r'^<p>', '', h)
    h = re.sub(r'</p>\s*$', '', h)
    CAP_CACHE[cap_md] = h
    return h

def apply_figures(frag, md_images):
    tags = list(IMG_TAG_RE.finditer(frag))
    if len(tags) != len(md_images):
        print(f'    WARNING image count mismatch: pandoc {len(tags)} vs md {len(md_images)}; skipping captions')
        return frag, 0
    for i, (tm, (cap_md, src_md)) in enumerate(zip(tags, md_images)):
        sm = SRC_RE.search(tm.group(0))
        src_html = sm.group(1) if sm else ''
        if urllib.parse.unquote(src_html) != urllib.parse.unquote(src_md):
            print(f'    WARNING image src mismatch at {i}: {src_html} vs {src_md}')
            return frag, 0
    out = []
    last = 0
    tag_cursor = 0
    for pm in re.finditer(r'<p>(.*?)</p>', frag, re.S):
        inner = pm.group(1)
        local_tags = list(IMG_TAG_RE.finditer(inner))
        if not local_tags:
            continue
        idxs = list(range(tag_cursor, tag_cursor + len(local_tags)))
        tag_cursor += len(local_tags)
        rest = IMG_TAG_RE.sub('', inner).strip()
        replacement_parts = []
        if rest == '':
            if len(local_tags) == 1:
                cap = caption_html(md_images[idxs[0]][0])
                fig = '<figure>' + local_tags[0].group(0)
                if cap.strip():
                    fig += '<figcaption>' + cap + '</figcaption>'
                fig += '</figure>'
            else:
                imgs = '\n'.join(t.group(0) for t in local_tags)
                fig = '<figure class="multi">\n' + imgs + '\n</figure>'
            replacement_parts.append(fig)
        else:
            pos = 0
            for t, idx in zip(local_tags, idxs):
                seg = inner[pos:t.start()].strip()
                if seg:
                    replacement_parts.append('<p>' + seg + '</p>')
                cap = caption_html(md_images[idx][0])
                fig = '<figure>' + t.group(0)
                if cap.strip():
                    fig += '<figcaption>' + cap + '</figcaption>'
                fig += '</figure>'
                replacement_parts.append(fig)
                pos = t.end()
            seg = inner[pos:].strip()
            if seg:
                replacement_parts.append('<p>' + seg + '</p>')
        out.append(frag[last:pm.start()])
        out.append('\n'.join(replacement_parts))
        last = pm.end()
    out.append(frag[last:])
    return ''.join(out), len(tags)

# ---------- Phase 1: convert all files ----------
print('Phase 1: pandoc conversion and preprocessing...')
t0 = time.time()
book_data = []
missing_anchor_log = []
unknown_href_log = []
leftover_math_log = []

for bi, b in enumerate(BOOKS):
    print(f"  Book {b['num']}: {b['title']} ({len(files_by_book[bi])} files)")
    work = []
    for p in files_by_book[bi]:
        md_text = read_markdown(p)
        md_images = extract_markdown_images(md_text)
        frag = run_pandoc_text(md_text)
        frag, nfig = apply_figures(frag, md_images)
        # collect ids in fragment
        ids = set(re.findall(r'\bid="([^"]*)"', frag)) | set(re.findall(r'\bname="([^"]*)"', frag))
        work.append({'path': p, 'prefix': file_meta[p]['prefix'], 'frag': frag, 'ids': ids,
                     'nfig': nfig, 'nimg_md': len(md_images)})
    book_data.append(work)

# global anchor map (for links whose filename is stale but anchor exists elsewhere)
anchor_to_paths = {}
for work in book_data:
    for w in work:
        for a in w['ids']:
            anchor_to_paths.setdefault(a, []).append(w['path'])

# link/anchor rewriting
print('  Rewriting links and anchoring ids...')
MATH_LIST = []          # list of (display, tex)
MATH_MAP = {}           # (display, tex) -> index

def register_math(display, tex):
    key = (bool(display), tex)
    idx = MATH_MAP.get(key)
    if idx is None:
        idx = len(MATH_LIST)
        MATH_MAP[key] = idx
        MATH_LIST.append((bool(display), tex))
    return idx

def rewrite_href(href, cur_path, cur_prefix, cur_ids):
    h = href.strip()
    if not h or h.startswith(('http://', 'https://', 'mailto:', 'ftp:', 'data:')):
        return h
    if h.startswith('#'):
        anchor = urllib.parse.unquote(h[1:])
        if anchor in cur_ids:
            return '#' + cur_prefix + anchor
        if anchor == '':
            return '#' + cur_prefix
        # fallback: try matching anchor with trailing/leading variants
        missing_anchor_log.append((cur_path.name, h))
        return '#' + cur_prefix
    m = re.match(r'^([^#]*\.md)(?:#(.*))?$', h)
    if m:
        fn = os.path.basename(urllib.parse.unquote(m.group(1)))
        anchor = urllib.parse.unquote(m.group(2)) if m.group(2) else None
        cands = basename_to_path.get(fn, [])
        if not cands:
            missing_anchor_log.append((cur_path.name, h))
            return h
        # prefer same book
        same = [c for c in cands if file_meta[c]['book'] == file_meta[cur_path]['book']]
        tgt = same[0] if same else cands[0]
        tprefix = file_meta[tgt]['prefix']
        tbook = file_meta[tgt]['book']
        valid = False
        if anchor is None:
            valid = True
        else:
            # find target ids for this file
            for w in book_data[tbook]:
                if w['path'] == tgt:
                    valid = anchor in w['ids']
                    break
            if not valid:
                # stale filename: try to find the anchor in another file/book
                g = anchor_to_paths.get(anchor, [])
                if g:
                    same_b = [x for x in g if file_meta[x]['book'] == file_meta[cur_path]['book']]
                    tgt = same_b[0] if same_b else g[0]
                    tprefix = file_meta[tgt]['prefix']
                    tbook = file_meta[tgt]['book']
                    valid = True
                else:
                    missing_anchor_log.append((cur_path.name, h))
        if tbook == file_meta[cur_path]['book']:
            if anchor is None or not valid:
                return '#' + tprefix
            return '#' + tprefix + anchor
        else:
            pdf_uri = (OUTDIR / BOOKS[tbook]['out']).as_uri()
            if anchor is None or not valid:
                return pdf_uri + '#' + tprefix
            return pdf_uri + '#' + tprefix + anchor
    # other relative links (e.g. images in links or files)
    if not h.startswith('#') and not h.startswith('/'):
        unknown_href_log.append((cur_path.name, h))
    return h

# store id lookup by path
ids_by_path = {}
for work in book_data:
    for w in work:
        ids_by_path[w['path']] = w['ids']

# rewrite per file
for work in book_data:
    for w in work:
        p = w['path']; prefix = w['prefix']; ids = w['ids']
        frag = w['frag']
        # rewrite href attributes
        def repl_href(m):
            return 'href="' + html.escape(rewrite_href(m.group(1), p, prefix, ids), quote=True) + '"'
        frag = re.sub(r'href="([^"]*)"', repl_href, frag)
        # rewrite img src to file URLs
        def repl_src(m):
            src = m.group(1)
            if src.startswith(('http://', 'https://', 'data:')):
                return m.group(0)
            rel = urllib.parse.unquote(src)
            if rel.startswith('./'):
                rel = rel[2:]
            ap = (REPO / rel).resolve()
            return 'src="' + ap.as_uri() + '"'
        frag = re.sub(r'src="([^"]*)"', repl_src, frag)
        # prefix ids and names
        def repl_id(m):
            attr, val, quote = m.group(1), m.group(2), m.group(3)
            return f'{attr}={quote}{prefix}{val}{quote}'
        frag = re.sub(r'\b(id|name)=(["\'])([^"\']*)\2', lambda m: f'{m.group(1)}={m.group(2)}{prefix}{m.group(3)}{m.group(2)}', frag)

        # extract math and replace with placeholders
        def repl_disp_p(m):
            tex = clean_math_span(m.group(1))
            idx = register_math(True, tex)
            return f'@@MATHBLOCK:{idx}@@'
        def repl_disp(m):
            tex = clean_math_span(m.group(1))
            idx = register_math(True, tex)
            return f'@@MATHBLOCK:{idx}@@'
        def repl_inline(m):
            tex = clean_math_span(m.group(1))
            idx = register_math(False, tex)
            return f'@@MATH:{idx}@@'

        frag = re.sub(r'<p>\s*<span class="math display">(.*?)</span>\s*</p>', repl_disp_p, frag, flags=re.S)
        frag = re.sub(r'<span class="math display">(.*?)</span>', repl_disp, frag, flags=re.S)
        frag = re.sub(r'<span class="math inline">(.*?)</span>', repl_inline, frag, flags=re.S)
        # leftover math spans?
        if re.search(r'class="math (inline|display)"', frag):
            leftover_math_log.append(p.name)
        w['frag'] = frag

print(f'  Phase 1 done in {time.time()-t0:.1f}s; unique math expressions: {len(MATH_LIST)}')
print(f'  Missing anchors: {len(missing_anchor_log)}; unknown hrefs: {len(unknown_href_log)}; leftover math files: {len(leftover_math_log)}')
for x in missing_anchor_log[:25]: print('    missing:', x)
for x in unknown_href_log[:15]: print('    unknown href:', x)
for x in leftover_math_log[:10]: print('    leftover math:', x)

# ---------- Phase 2: render math via node/mathjax ----------
print('Phase 2: rendering math with MathJax CHTML...')
t1 = time.time()
NODE_ENV = ensure_mathjax()
math_in = BUILD / 'math_all_in.json'
math_out = BUILD / 'math_all_out.json'
with open(math_in, 'w') as f:
    json.dump({'math': [{'tex': tex, 'display': disp} for disp, tex in MATH_LIST]}, f)
r = subprocess.run(['node', str(SCRIPT_DIR / 'render_math.js'), str(math_in), str(math_out)],
                   capture_output=True, text=True, env=NODE_ENV)
print('  node:', r.stderr.strip()[:3000])
if r.returncode != 0:
    print(r.stdout[-2000:]); sys.exit(1)
with open(math_out) as f:
    math_res = json.load(f)
RENDERED = [x['html'] for x in math_res['results']]
errors = [(i, MATH_LIST[i][1][:120], math_res['results'][i]['error']) for i in range(len(MATH_LIST)) if math_res['results'][i]['error']]
print(f'  rendered {len(RENDERED)} unique math in {time.time()-t1:.1f}s; errors: {len(errors)}')
for e in errors[:20]:
    print('   ERR', e)

# embed CHTML fonts as base64 data URIs in CSS
FONTDIR = BUILD / 'node_modules/mathjax-full/es5/output/chtml/fonts/woff-v2'
css = math_res['css']
def embed_font(m):
    fn = os.path.basename(m.group(1))
    fp = FONTDIR / fn
    b64 = base64.b64encode(fp.read_bytes()).decode('ascii')
    return f'url("data:font/woff;base64,{b64}")'
css = re.sub(r'url\("fonts/([^"]+)"\)', embed_font, css)

# ---------- Phase 3: assemble HTML ----------
print('Phase 3: assembling HTML books...')

PRINT_CSS = r'''
@page { size: A4; margin: 20mm 18mm 22mm 18mm; }
@page :first { margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  font-family: "Noto Serif", "Liberation Serif", Georgia, serif;
  font-size: 10.4pt; line-height: 1.55; color: #1b1b1b;
  text-align: justify; hyphens: auto; -webkit-hyphens: auto;
}
p { margin: 0 0 0.62em; orphans: 3; widows: 3; }
p:has(> a[id]:only-child) { margin: 0; padding: 0; height: 0; line-height: 0; font-size: 0; overflow: hidden; }
a { color: #15558a; text-decoration: none; }
strong, b { font-weight: 700; }
em, i { font-style: italic; }
sup, sub { line-height: 0; }

/* Cover */
.cover {
  width: 210mm; height: 297mm; overflow: hidden;
  background: linear-gradient(160deg, #f7f5f0 0%, #eef2f6 100%);
  color: #142b47; break-after: page;
  display: flex; flex-direction: column; justify-content: space-between;
  padding: 34mm 26mm 28mm 26mm; text-align: left; hyphens: manual;
}
.cover .series { font-family: "Noto Sans", sans-serif; font-size: 15pt; letter-spacing: 0.08em; text-transform: uppercase; color: #365a80; font-weight: 600; }
.cover .rule { width: 34mm; height: 2.2mm; background: #1f4e79; margin-top: 6mm; }
.cover .booknum { font-family: "Noto Sans", sans-serif; font-size: 13pt; letter-spacing: 0.14em; text-transform: uppercase; color: #5b7895; margin-bottom: 7mm; font-weight: 600; }
.cover .cover-title { font-family: "Noto Sans", sans-serif; font-size: 37pt; line-height: 1.12; font-weight: 700; color: #122940; margin: 0; border: none; padding: 0; max-width: 150mm; }
.cover .foot { font-family: "Noto Sans", sans-serif; font-size: 9.5pt; color: #5b6f85; letter-spacing: 0.04em; }

/* Chapters */
section.chapter { break-before: auto; }
section.chapter + section.chapter { break-before: page; }
h1, h2, h3, h4, h5, h6 {
  font-family: "Noto Sans", "Liberation Sans", sans-serif;
  color: #13304d; line-height: 1.25; break-after: avoid;
  text-align: left; hyphens: manual;
}
h1 { font-size: 22pt; font-weight: 700; margin: 0 0 0.75em; padding-bottom: 0.32em; border-bottom: 1.6pt solid #1f4e79; }
h2 { font-size: 15pt; font-weight: 650; margin: 1.55em 0 0.5em; color: #1b4368; }
h3 { font-size: 12.3pt; font-weight: 650; margin: 1.25em 0 0.42em; }
h4 { font-size: 11pt; font-weight: 650; margin: 1.1em 0 0.35em; }
h5, h6 { font-size: 10.4pt; font-weight: 600; margin: 1em 0 0.3em; }

ul, ol { margin: 0.25em 0 0.7em; padding-left: 1.55em; line-height: 1.45; }
li { margin: 0.16em 0; }
li > p { margin: 0.18em 0; }
li ul, li ol { margin: 0.1em 0 0.15em; }
blockquote { margin: 0.7em 0; padding: 0.1em 0 0.1em 0.9em; border-left: 2pt solid #b9c8d6; color: #333; }

code {
  font-family: "Inconsolata", "DejaVu Sans Mono", monospace;
  font-size: 0.94em; background: #f1f3f5; padding: 0.03em 0.26em; border-radius: 2px;
  hyphens: none;
}
pre {
  font-family: "Inconsolata", "DejaVu Sans Mono", monospace;
  font-size: 8.35pt; line-height: 1.36; background: #f7f8fa;
  border: 0.5pt solid #d7dde3; border-left: 2.4pt solid #9db3c8; border-radius: 2px;
  padding: 5.5pt 7pt; margin: 0.55em 0 0.85em;
  white-space: pre-wrap; overflow-wrap: anywhere; word-break: break-word;
  text-align: left; hyphens: none; tab-size: 4;
}
pre code { background: none; padding: 0; font-size: inherit; border-radius: 0; }

table { border-collapse: collapse; width: 100%; margin: 0.75em 0 1em; font-size: 9.2pt; line-height: 1.35; }
th, td { border: 0.5pt solid #c7ced6; padding: 3.2pt 4.8pt; vertical-align: top; text-align: left; hyphens: auto; }
th { background: #edf1f5; font-family: "Noto Sans", sans-serif; font-weight: 600; }
tr { break-inside: avoid; }

figure { margin: 0.9em 0 1.1em; break-inside: avoid; text-align: center; }
figure.multi { display: flex; flex-wrap: wrap; gap: 5pt 10pt; justify-content: center; align-items: flex-start; }
figure.multi img { margin: 0; max-width: calc(50% - 5pt); height: auto; }
figure img, img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
img { margin: 0.7em auto 0.9em; break-inside: avoid; }
figure img { margin: 0 auto 0.35em; max-height: 225mm; }
figcaption { font-size: 9.1pt; line-height: 1.4; color: #3b3b3b; text-align: left; hyphens: auto; margin: 0.25em auto 0; max-width: 96%; }
figcaption code { font-size: 0.95em; }

hr { border: none; border-top: 0.6pt solid #c9d2db; margin: 1.2em 0; }

/* Math */
mjx-container[jax="CHTML"] { line-height: 0; }
.math-display { margin: 0.85em 0 0.7em; text-align: center; break-inside: avoid; }
.math-display mjx-container[jax="CHTML"][display="true"] { display: block; text-align: center; margin: 0; }
.math.inline { white-space: nowrap; }
.math-error { color: #a00; font-family: monospace; font-size: 0.9em; }

p[align="right"] {
  text-align: right; margin: -0.55em 0 0.85em; font-size: 0.94em; color: #333;
  font-family: "Noto Serif", serif;
}
'''

# replace math placeholders
def fill_math(frag):
    def rep_block(m):
        i = int(m.group(1))
        return '<div class="math-display">' + RENDERED[i] + '</div>'
    def rep_inline(m):
        i = int(m.group(1))
        return '<span class="math inline">' + RENDERED[i] + '</span>'
    frag = re.sub(r'@@MATHBLOCK:(\d+)@@', rep_block, frag)
    frag = re.sub(r'@@MATH:(\d+)@@', rep_inline, frag)
    return frag

book_html_paths = []
for bi, b in enumerate(BOOKS):
    parts = []
    for w in book_data[bi]:
        frag = fill_math(w['frag'])
        parts.append(f'<section class="chapter" id="{w["prefix"]}" data-src="{w["path"].name}">\n{frag}\n</section>')
    cover = f'''<div class="cover">
  <div>
    <div class="series">Dive into Deep Learning</div>
    <div class="rule"></div>
  </div>
  <div>
    <div class="booknum">Book {b["num"]} of 4</div>
    <div class="cover-title">{html.escape(b["title"])}</div>
  </div>
  <div class="foot">Dive into Deep Learning &middot; {html.escape(b["title"])}</div>
</div>'''
    title = f'Dive into Deep Learning — Book {b["num"]}: {b["title"]}'
    doc = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>{css}</style>
<style>{PRINT_CSS}</style>
</head>
<body>
{cover}
<main>
{chr(10).join(parts)}
</main>
</body>
</html>'''
    hp = HTMLDIR / f'book{b["num"]}.html'
    hp.write_text(doc, encoding='utf-8')
    book_html_paths.append(hp)
    print(f'  wrote {hp.name}: {len(doc)/1024/1024:.1f} MB, {len(book_data[bi])} sections')

# ---------- Phase 4: print via Chrome CDP + stamp footer ----------
print('Phase 4: printing PDFs with Chrome...')
import fitz  # PyMuPDF

FOOT_FONT = 'helv'
FOOT_SIZE = 7.8
FOOT_COLOR = (0.42, 0.45, 0.48)

for bi, b in enumerate(BOOKS):
    hp = book_html_paths[bi]
    raw_pdf = BUILD / f'book{b["num"]}-raw.pdf'
    out_pdf = OUTDIR / b['out']
    t2 = time.time()
    r = subprocess.run(['node', str(SCRIPT_DIR / 'print_pdf.js'), hp.as_uri(), str(raw_pdf)],
                       capture_output=True, text=True, timeout=1800, env=NODE_ENV)
    print(f"  Book {b['num']} chrome ({time.time()-t2:.1f}s): {r.stderr.strip()[-400:]}")
    if r.returncode != 0:
        print(r.stdout[-1000:]); sys.exit(1)
    doc = fitz.open(raw_pdf)
    n = doc.page_count
    footer_left = f'Dive into Deep Learning · {b["title"]}'
    for i in range(1, n):  # skip cover
        page = doc[i]
        W, H = page.rect.width, page.rect.height
        y = H - 33
        left_x = 18 * 72 / 25.4  # 18mm
        right_x = W - 18 * 72 / 25.4
        page.insert_text((left_x, y), footer_left, fontname=FOOT_FONT, fontsize=FOOT_SIZE, color=FOOT_COLOR)
        pnum = str(i)  # content pages numbered from 1
        tw = fitz.get_text_length(pnum, fontname=FOOT_FONT, fontsize=FOOT_SIZE)
        page.insert_text((right_x - tw, y), pnum, fontname=FOOT_FONT, fontsize=FOOT_SIZE, color=FOOT_COLOR)
    # Convert Chrome's file-launch links for cross-book references into remote
    # GoToR actions with named destinations.
    for i in range(n):
        page = doc[i]
        for l in page.get_links():
            f = l.get('file', '')
            if l.get('kind') == fitz.LINK_LAUNCH and '#' in f:
                base, anchor = f.split('#', 1)
                if anchor.startswith('nameddest='):
                    anchor = anchor[len('nameddest='):]
                rect = l['from']
                page.delete_link(l)
                page.insert_link({'kind': fitz.LINK_GOTOR, 'from': rect, 'file': base, 'page': -1, 'to': anchor})
    doc.set_metadata({
        'title': f'Dive into Deep Learning — Book {b["num"]}: {b["title"]}',
        'author': 'Dive into Deep Learning',
        'subject': b['title'],
        'keywords': 'deep learning, machine learning, book',
        'creator': 'Dive into Deep Learning Markdown renderer',
        'producer': 'Google Chrome / PyMuPDF',
    })
    raw_toc = doc.get_toc(simple=True)
    clean_toc = []
    for level, title, page in raw_toc:
        if page <= 1:
            continue
        if len(title) >= 2 and len(title) % 2 == 0:
            half = len(title) // 2
            if title[:half] == title[half:]:
                title = title[:half]
        clean_toc.append([level, title, page])
    doc.set_toc(clean_toc)
    doc.save(out_pdf, garbage=3, deflate=True)
    doc.close()
    print(f"    -> {out_pdf.name}: {n} pages, {out_pdf.stat().st_size/1024/1024:.1f} MB, outline entries: {len(clean_toc)}")

# ---------- Phase 5: fix cross-book anchors that have no named destination ----------
print('Phase 5: validating cross-book link destinations...')
pdf_paths = {b['out']: OUTDIR / b['out'] for b in BOOKS}
dest_names = {}
for fn, path in pdf_paths.items():
    d = fitz.open(path)
    dest_names[fn] = d.resolve_names()
    d.close()
for fn, path in pdf_paths.items():
    doc = fitz.open(path)
    fixed = 0
    for i in range(doc.page_count):
        page = doc[i]
        for l in page.get_links():
            f = l.get('file', '')
            if l.get('kind') == fitz.LINK_LAUNCH and '#nameddest=' in f:
                base, anc = f.split('#nameddest=', 1)
                tgt = os.path.basename(base)
                if tgt not in dest_names or anc in dest_names[tgt]:
                    continue
                prefix = anc.split('-')[0] + '-' if '-' in anc else None
                candidates = [n for n in dest_names[tgt] if prefix and n.startswith(prefix)]
                if candidates:
                    fb = min(candidates, key=lambda n: dest_names[tgt][n].get('page', 0))
                elif dest_names[tgt]:
                    fb = min(dest_names[tgt].keys(), key=lambda n: dest_names[tgt][n].get('page', 0))
                else:
                    continue
                rect = l['from']
                page.delete_link(l)
                page.insert_link({'kind': fitz.LINK_GOTOR, 'from': rect, 'file': base, 'page': -1, 'to': fb})
                fixed += 1
    if fixed:
        tmp = path.with_suffix('.pdf.tmp')
        doc.save(tmp, garbage=3, deflate=True)
        doc.close()
        os.replace(tmp, path)
    else:
        doc.close()
    print(f"  {fn}: fallback-fixed links: {fixed}")

print('All done.')
