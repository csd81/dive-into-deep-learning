#!/usr/bin/env python3
"""Check that all Markdown math renders with GitHub's own math pipeline.

What it does
------------
1. Sends every Markdown file (default: ``book*/*.md``) through GitHub's
   Markdown API (``POST /markdown``, ``mode: gfm``), which is the exact
   CommonMark/GFM preprocessing GitHub runs before MathJax.  Large files are
   split at block boundaries (never inside code fences or display math) and
   several chunks are packed into one request (the API accepts <= 400 KB),
   with per-chunk caching so re-runs only re-send changed chunks.
2. Parses the returned ``<math-renderer>`` elements, strips the ``$``/``$$``
   delimiters, and typesets every unique expression with MathJax (SVG output)
   in headless Chrome.  Any ``data-mjx-error``/``merror`` node, or a control
   sequence rendered in red (undefined macro), is reported as an error.
3. Walks the rendered HTML text outside ``<pre>``, ``<code>`` and
   ``<math-renderer>`` and reports stray ``$`` characters.  Literal dollars
   escaped in the source as ``\\$`` are counted and reported separately from
   unexpected strays (which mean unpaired/boundary-invalid math).
4. Runs the cheap static checks from CLAUDE.md: control characters, banned
   macros, and the ~2000 page-wide ``{`` complexity cap.

Usage
-----
    python3 tools/check_github_math.py                 # all books
    python3 tools/check_github_math.py "book 1 basics" # a directory or files
    GITHUB_TOKEN=ghp_... python3 tools/check_github_math.py  # 5000 req/h

Unauthenticated GitHub API requests are limited to 60/hour; the Markdown API
counts against the core limit.  Set ``GITHUB_TOKEN`` (or ``GH_TOKEN``) if you
hit the limit.  Network access is required for the API and (on first run)
for downloading MathJax and locating Chrome.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import html as _html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = Path(os.environ.get("D2L_GH_MATH_CACHE", "/tmp/d2l-gh-math-cache"))
MATHJAX_VERSION = "3.2.2"
MATHJAX_CDN = (
    f"https://cdn.jsdelivr.net/npm/mathjax-full@{MATHJAX_VERSION}/es5/tex-svg-full.js"
)
MAX_REQUEST_BYTES = 370_000  # API rejects text over 400 KB (leave headroom)
MAX_CHUNK_BYTES = 100_000    # small chunks pack efficiently & cache granularly
MATHJAX_BATCH = 2500

BANNED_MACRO_RE = re.compile(
    r"\\(DeclareMathOperator|DeclarePairedDelimiters|renewtagform|newtagform|"
    r"colorbox|fcolorbox|hphantom|vphantom|phantom|operatorname|Newextarrow|"
    r"definecolor|mathchoice|unicode|mmlToken|tag)([^a-zA-Z]|$)"
)
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")


# --------------------------------------------------------------------------
# Markdown chunking (keep code fences and display math blocks intact)
# --------------------------------------------------------------------------

def split_blocks(text: str) -> list[str]:
    """Split Markdown into top-level blocks separated by blank lines.

    Fenced code blocks and display-math blocks (``$$...$$``) are never split.
    """
    lines = text.splitlines(keepends=True)
    blocks: list[str] = []
    cur: list[str] = []
    fence: str | None = None  # opening fence marker (e.g. ```)
    for line in lines:
        if fence is not None:
            cur.append(line)
            m = FENCE_RE.match(line)
            if m:
                marker = m.group(1)
                if marker[0] == fence[0] and len(marker) >= len(fence) and not m.group(2).strip():
                    fence = None
                    blocks.append("".join(cur))
                    cur = []
            continue
        m = FENCE_RE.match(line)
        if m:
            if cur:
                blocks.append("".join(cur))
                cur = []
            fence = m.group(1)
            cur.append(line)
            continue
        if not line.strip():
            if cur:
                blocks.append("".join(cur))
                cur = []
            continue
        cur.append(line)
    if cur:
        blocks.append("".join(cur))

    # Merge blocks with an unbalanced number of unescaped $$ (display math
    # spanning blank lines, though GitHub normally requires blank lines
    # around display math).
    merged: list[str] = []
    pending: str | None = None
    for b in blocks:
        if pending is not None:
            b = pending + "\n\n" + b
            pending = None
        if len(re.findall(r"(?<!\\)\$\$", b)) % 2 == 1:
            pending = b
        else:
            merged.append(b)
    if pending is not None:
        merged.append(pending)
    return merged


def chunk_file(text: str, max_bytes: int = MAX_CHUNK_BYTES) -> list[str]:
    """Return chunks of a file that each fit in max_bytes, split at blocks."""
    blocks = split_blocks(text)
    chunks: list[str] = []
    cur: list[str] = []
    cur_size = 0
    for b in blocks:
        b_bytes = len(b.encode("utf-8")) + 2
        if b_bytes > max_bytes:
            # Very rare: one huge block. Split by lines as a fallback.
            if cur:
                chunks.append("\n\n".join(cur))
                cur, cur_size = [], 0
            lines = b.splitlines(keepends=True)
            piece: list[str] = []
            size = 0
            for line in lines:
                lb = len(line.encode("utf-8"))
                if piece and size + lb > max_bytes:
                    chunks.append("".join(piece))
                    piece, size = [], 0
                piece.append(line)
                size += lb
            if piece:
                chunks.append("".join(piece))
            continue
        if cur and cur_size + b_bytes > max_bytes:
            chunks.append("\n\n".join(cur))
            cur, cur_size = [], 0
        cur.append(b)
        cur_size += b_bytes
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


# --------------------------------------------------------------------------
# GitHub Markdown API
# --------------------------------------------------------------------------

def post_markdown(text: str, token: str | None, timeout: int = 120) -> str:
    data = json.dumps({"text": text, "mode": "gfm"}).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/vnd.github+json",
        "User-Agent": "d2l-github-math-check",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        "https://api.github.com/markdown", data=data, headers=headers, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def check_rate_limit(token: str | None) -> None:
    headers = {"User-Agent": "d2l-github-math-check", "Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        req = urllib.request.Request("https://api.github.com/rate_limit", headers=headers)
        d = json.loads(urllib.request.urlopen(req, timeout=20).read())
        core = d["resources"]["core"]
        print(
            f"GitHub API quota: {core['remaining']}/{core['limit']} remaining, "
            f"resets {_dt.datetime.fromtimestamp(core['reset'], _dt.timezone.utc):%H:%M:%S} UTC"
        )
    except Exception as e:  # pragma: no cover
        print(f"(could not query GitHub rate limit: {e})")


def send_requests(
    files: dict[str, str], token: str | None, cache_dir: Path | None
) -> dict[str, list[str]]:
    """Return {path: [chunk html, ...]} using API, batching uncached chunks."""
    file_chunks: dict[str, list[str]] = {}
    chunk_keys: dict[str, list[str]] = {}
    for path, text in files.items():
        chunks = chunk_file(text)
        file_chunks[path] = chunks
        chunk_keys[path] = [hashlib.sha256(c.encode("utf-8")).hexdigest() for c in chunks]

    cache: dict[str, str] = {}
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for p in cache_dir.glob("*.html"):
            cache[p.stem] = p.read_text(encoding="utf-8")

    results: dict[str, list[str]] = {p: [cache.get(k, "") for k in keys] for p, keys in chunk_keys.items()}
    pending: list[tuple[str, int, str, str]] = []  # (path, idx, key, chunk)
    seen = set()
    for path, chunks in file_chunks.items():
        for i, (c, k) in enumerate(zip(chunks, chunk_keys[path])):
            if k in cache or k in seen:
                continue
            seen.add(k)
            pending.append((path, i, k, c))

    print(f"{len(files)} files, {sum(len(v) for v in file_chunks.values())} chunks, "
          f"{len(pending)} uncached chunks to send")

    # Pack pending chunks into API requests.
    requests: list[list[tuple[str, int, str, str]]] = []
    cur: list[tuple[str, int, str, str]] = []
    cur_bytes = 0
    for item in pending:
        b = len(item[3].encode("utf-8")) + 100
        if cur and cur_bytes + b > MAX_REQUEST_BYTES:
            requests.append(cur)
            cur, cur_bytes = [], 0
        cur.append(item)
        cur_bytes += b
    if cur:
        requests.append(cur)

    for ri, req_items in enumerate(requests, 1):
        nonce = hashlib.sha256(
            "".join(it[2] for it in req_items).encode("ascii")
        ).hexdigest()[:12]
        marker_pat = re.compile(
            r'<span[^>]*\bid="user-content-d2l-ghm-' + re.escape(nonce) + r'-(\d+)"[^>]*></span>'
        )
        parts = []
        for j, (_path, _idx, _key, chunk) in enumerate(req_items):
            parts.append(f'<span id="d2l-ghm-{nonce}-{j}"></span>\n\n{chunk}\n\n')
        body = "".join(parts)
        print(f"  API request {ri}/{len(requests)}: {len(req_items)} chunks, "
              f"{len(body.encode('utf-8')) / 1024:.0f} KB")
        for attempt in range(3):
            try:
                resp = post_markdown(body, token)
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode("utf-8", "replace")[:500]
                if e.code in (403, 429):
                    print(f"GitHub API refused the request (HTTP {e.code}): {msg}")
                    check_rate_limit(token)
                    print("Set GITHUB_TOKEN=... to raise the limit.")
                    sys.exit(2)
                if attempt == 2:
                    raise RuntimeError(f"GitHub API HTTP {e.code}: {msg}") from e
                print(f"  retry after HTTP {e.code}: {msg[:200]}")
            except urllib.error.URLError as e:
                if attempt == 2:
                    raise
                print(f"  retry after network error: {e}")
        matches = list(marker_pat.finditer(resp))
        if len(matches) != len(req_items):
            raise RuntimeError(
                f"expected {len(req_items)} chunk markers in API response, found {len(matches)}"
            )
        for j, (path, idx, key, _chunk) in enumerate(req_items):
            start = matches[j].end()
            end = matches[j + 1].start() if j + 1 < len(matches) else len(resp)
            segment = resp[start:end]
            results[path][idx] = segment
            if cache_dir is not None:
                (cache_dir / f"{key}.html").write_text(segment, encoding="utf-8")
    return results


# --------------------------------------------------------------------------
# HTML analysis: math-renderer extraction and stray $ outside code
# --------------------------------------------------------------------------

MATH_RENDERER_RE = re.compile(
    r"<math-renderer([^>]*)>(.*?)</math-renderer>", re.S | re.I
)
SKIP_TAGS = {"pre", "code", "script", "style", "math-renderer"}


class _StrayDollarParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.stack: list[str] = []
        self.strays: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag in SKIP_TAGS:
            self.stack.append(tag)
        else:
            self.stack.append("")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        # pop until matching skip tag if present, else pop one
        if tag in SKIP_TAGS:
            while self.stack:
                top = self.stack.pop()
                if top == tag:
                    break
        elif self.stack:
            self.stack.pop()

    def handle_data(self, data: str) -> None:
        if any(t in SKIP_TAGS for t in self.stack):
            return
        if "$" not in data:
            return
        idx = -1
        while True:
            idx = data.find("$", idx + 1)
            if idx < 0:
                break
            ctx = data[max(0, idx - 60): idx + 60].replace("\n", " ")
            self.strays.append(ctx)


def extract_math(segment: str) -> list[tuple[str, bool]]:
    out = []
    for m in MATH_RENDERER_RE.finditer(segment):
        attrs, inner = m.group(1), m.group(2)
        display = "js-display-math" in attrs or "display: block" in attrs
        # DOM textContent: drop real tags, then unescape HTML entities.
        # The Markdown API double-escapes '<'/'>' inside math (&amp;lt;), so
        # unescape twice to get the TeX MathJax actually typesets.
        text = re.sub(r"<[^>]*>", "", inner)
        text = _html.unescape(_html.unescape(text))
        s = text.strip()
        if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
            tex = s[2:-2]
            display = True
        elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
            tex = s[1:-1]
        else:
            tex = s
        out.append((tex, display))
    return out


def find_stray_dollars(segment: str) -> list[str]:
    p = _StrayDollarParser()
    p.feed(segment)
    p.close()
    return p.strays


def count_source_escaped_dollars(chunk: str) -> int:
    """Count \\$ escapes in source outside fenced blocks and inline code."""
    # Remove fenced code blocks.
    out_lines: list[str] = []
    fence: str | None = None
    for line in chunk.splitlines(keepends=True):
        m = FENCE_RE.match(line)
        if fence is not None:
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) and not m.group(2).strip():
                fence = None
            continue
        if m:
            fence = m.group(1)
            continue
        out_lines.append(line)
    text = "".join(out_lines)
    # Remove inline code spans (`...`, ``...``).
    text = re.sub(r"(`+)(?:(?!\1).)*?\1", "", text, flags=re.S)
    count = 0
    for i, ch in enumerate(text):
        if ch != "$":
            continue
        j = i - 1
        bs = 0
        while j >= 0 and text[j] == "\\":
            bs += 1
            j -= 1
        if bs % 2 == 1:
            count += 1
    return count


# --------------------------------------------------------------------------
# Headless Chrome + MathJax typesetting
# --------------------------------------------------------------------------

def find_chrome() -> str:
    for cand in [os.environ.get("CHROME_BIN"), "google-chrome", "chromium", "chromium-browser"]:
        if cand and shutil.which(cand):
            return shutil.which(cand)  # type: ignore[return-value]
    raise RuntimeError("No Chrome/Chromium binary found (set CHROME_BIN)")


def find_mathjax_bundle(cache_dir: Path) -> Path:
    env = os.environ.get("MATHJAX_SVG")
    candidates = [
        Path(env) if env else None,
        REPO / "tools/render_pdf/node_modules/mathjax-full/es5/tex-svg-full.js",
        Path("/tmp/d2l-pdf-build/node_modules/mathjax-full/es5/tex-svg-full.js"),
    ]
    for c in candidates:
        if c and c.is_file():
            return c
    dst = cache_dir / f"tex-svg-full-{MATHJAX_VERSION}.js"
    if not dst.is_file():
        print(f"Downloading MathJax {MATHJAX_VERSION} bundle ({MATHJAX_CDN})...")
        cache_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(MATHJAX_CDN, timeout=120) as r:
            dst.write_bytes(r.read())
    return dst


def typeset_with_chrome(
    exprs: list[tuple[str, bool]], chrome: str, bundle: Path
) -> list[dict[int, str]]:
    """Return a list of error dicts {index: message} for each batch."""
    all_errors: list[dict[int, str]] = []
    tmpdir = Path(tempfile.mkdtemp(prefix="d2l-ghm-"))
    bundle_url = bundle.resolve().as_uri()
    for bstart in range(0, len(exprs), MATHJAX_BATCH):
        batch = exprs[bstart:bstart + MATHJAX_BATCH]
        items_json = json.dumps(
            [{"tex": t, "display": d} for t, d in batch]
        ).replace("</", "<\\/")
        html_doc = f"""<!doctype html><html><head><meta charset="utf-8">
<script>window.MathJax = {{ startup: {{ typeset: false }}, options: {{ enableMenu: false }} }};</script>
<script src="{bundle_url}"></script>
</head><body><pre id="RESULT">pending</pre>
<script>
const items = {items_json};
MathJax.startup.promise.then(() => {{
  const errors = [];
  for (let i = 0; i < items.length; i++) {{
    try {{
      const node = MathJax.tex2svg(items[i].tex, {{display: items[i].display}});
      const errEl = node.querySelector('[data-mjx-error], [data-mml-node="merror"]');
      let msg = null;
      if (errEl) {{
        msg = errEl.getAttribute('data-mjx-error') ||
              errEl.getAttribute('title') ||
              errEl.textContent.slice(0, 120);
      }} else {{
        const red = node.querySelector('mtext[mathcolor="red"]');
        if (red && /^\\\\/.test(red.textContent)) {{
          msg = 'Undefined control sequence: ' + red.textContent.slice(0, 80);
        }}
      }}
      if (msg) errors.push({{i, err: msg}});
    }} catch (e) {{
      errors.push({{i, err: String((e && e.message) || e).slice(0, 200)}});
    }}
  }}
  document.getElementById('RESULT').textContent = JSON.stringify({{total: items.length, errors}});
}}).catch(e => {{
  document.getElementById('RESULT').textContent = JSON.stringify({{fatal: String((e && e.message) || e)}});
}});
</script></body></html>"""
        page = tmpdir / f"probe-{bstart}.html"
        page.write_text(html_doc, encoding="utf-8")
        profile = tmpdir / f"profile-{bstart}"
        cmd = [
            chrome, "--headless=new", "--no-sandbox", "--disable-gpu",
            "--disable-dev-shm-usage", "--allow-file-access-from-files",
            "--no-first-run", "--no-default-browser-check",
            "--mute-audio", f"--user-data-dir={profile}",
            "--virtual-time-budget=120000", "--dump-dom", page.as_uri(),
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=300,
                errors="replace",
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"Chrome timed out typesetting batch at {bstart}") from e
        dom = proc.stdout
        m = re.search(r'<pre id="RESULT">(.*?)</pre>', dom, re.S)
        if not m:
            raise RuntimeError(
                f"Chrome produced no result for batch {bstart}; stderr: {proc.stderr[-500:]}"
            )
        raw = _html.unescape(m.group(1))
        data = json.loads(raw)
        if "fatal" in data:
            raise RuntimeError(f"MathJax failed: {data['fatal']}")
        errs = {bstart + e["i"]: e["err"] for e in data["errors"]}
        all_errors.append(errs)
        print(f"  MathJax batch {bstart // MATHJAX_BATCH + 1}: "
              f"{len(batch)} expressions, {len(errs)} errors")
    return all_errors


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def collect_files(args: list[str]) -> list[Path]:
    if not args:
        paths = sorted(REPO.glob("book*/*.md"))
    else:
        paths = []
        for a in args:
            p = Path(a)
            if not p.is_absolute():
                p = (Path.cwd() / p).resolve()
            if p.is_dir():
                paths.extend(sorted(p.glob("*.md")))
            elif p.is_file():
                paths.append(p)
            else:
                raise SystemExit(f"not found: {a}")
    return paths


def display_path(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="Markdown files or directories (default: book*/*.md)")
    ap.add_argument("--token", default=os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"),
                    help="GitHub token (or GITHUB_TOKEN/GH_TOKEN env)")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE), help="API response cache dir")
    ap.add_argument("--no-cache", action="store_true", help="ignore/skip the API cache")
    ap.add_argument("--no-chrome", action="store_true", help="skip MathJax typesetting")
    ap.add_argument("--json", dest="json_out", help="write machine-readable report to this path")
    ns = ap.parse_args()

    paths = collect_files(ns.paths)
    if not paths:
        print("no Markdown files found")
        return 0

    files: dict[str, str] = {}
    static_errors: list[str] = []
    for p in paths:
        dp = display_path(p)
        text = p.read_text(encoding="utf-8")
        files[dp] = text
        for i, line in enumerate(text.splitlines(), 1):
            if CONTROL_CHAR_RE.search(line):
                static_errors.append(f"{dp}:{i}: control character in source")
            for m in BANNED_MACRO_RE.finditer(line):
                static_errors.append(f"{dp}:{i}: banned GitHub macro \\{m.group(1)}")

    check_rate_limit(ns.token)
    cache_dir = None if ns.no_cache else Path(ns.cache)
    html_chunks = send_requests(files, ns.token, cache_dir)

    # Collect unique math expressions and stray dollars.
    unique: dict[tuple[str, bool], list[tuple[str, int]]] = {}
    file_math_counts: dict[str, int] = {}
    strays_report: list[dict] = []
    for path, chunks in html_chunks.items():
        math_count = 0
        for ci, (chunk, seg) in enumerate(zip(chunk_file(files[path]), chunks)):
            exprs = extract_math(seg)
            math_count += len(exprs)
            for ei, (tex, display) in enumerate(exprs):
                unique.setdefault((tex, display), []).append((path, ci))
            strays = find_stray_dollars(seg)
            if strays:
                escaped_src = count_source_escaped_dollars(chunk)
                unexpected = max(0, len(strays) - escaped_src)
                strays_report.append({
                    "file": path, "chunk": ci, "count": len(strays),
                    "escaped_in_source": escaped_src,
                    "unexpected": unexpected,
                    "expected_currency": unexpected == 0,
                    "items": strays,
                })
        file_math_counts[path] = math_count
        # Page-wide cap estimate from the API math chunks.
        complexity = 0
        for ci, seg in enumerate(chunks):
            for tex, _display in extract_math(seg):
                complexity += tex.count("{") + 1
        if complexity > 1800:
            static_errors.append(
                f"{path}: estimated math complexity {complexity} > 1800 "
                f"(may hit GitHub's 2000-brace page cap)"
            )

    expr_list = list(unique.keys())
    print(f"MathJax: {sum(file_math_counts.values())} expressions, "
          f"{len(expr_list)} unique")

    render_errors: list[dict] = []
    if not ns.no_chrome and expr_list:
        chrome = find_chrome()
        bundle = find_mathjax_bundle(Path(ns.cache))
        batches = typeset_with_chrome(expr_list, chrome, bundle)
        merged: dict[int, str] = {}
        for d in batches:
            merged.update(d)
        for idx, err in sorted(merged.items()):
            tex, display = expr_list[idx]
            locs = unique[(tex, display)]
            render_errors.append({
                "file": locs[0][0], "occurrences": sorted({p for p, _ in locs}),
                "tex": tex[:300], "display": display, "error": err,
            })

    # Summary
    total_math = sum(file_math_counts.values())
    unexpected_strays = [s for s in strays_report if not s["expected_currency"]]
    unexpected_count = sum(s["unexpected"] for s in strays_report)
    expected_currency = sum(s["count"] - s["unexpected"] for s in strays_report)

    print("\n=== Summary ===")
    print(f"files checked:            {len(files)}")
    print(f"math expressions:         {total_math} ({len(expr_list)} unique)")
    print(f"MathJax render errors:    {len(render_errors)}")
    print(f"static source errors:     {len(static_errors)}")
    print(f"stray $ accounted as \\$:  {expected_currency}")
    print(f"stray $ (unexpected):     {unexpected_count} "
          f"in {len(unexpected_strays)} chunk(s)")

    if static_errors:
        print("\nStatic source errors:")
        for e in static_errors[:50]:
            print("  " + e)
        if len(static_errors) > 50:
            print(f"  ... and {len(static_errors) - 50} more")
    if render_errors:
        print("\nMathJax errors:")
        for e in render_errors[:50]:
            print(f"  {e['file']}: [{e['display'] and 'display' or 'inline'}] "
                  f"{e['error']}: {e['tex'][:160]!r}")
        if len(render_errors) > 50:
            print(f"  ... and {len(render_errors) - 50} more")
    if unexpected_strays:
        print("\nUnexpected stray $ outside code:")
        for s in unexpected_strays[:20]:
            print(f"  {s['file']} (chunk {s['chunk']}): {s['count']} stray, "
                  f"{s['escaped_in_source']} escaped in source")
            for ctx in s["items"][:5]:
                print(f"    ...{ctx.strip()[:120]}...")

    report = {
        "files": len(files),
        "math_expressions": total_math,
        "unique_expressions": len(expr_list),
        "render_errors": render_errors,
        "static_errors": static_errors,
        "strays": strays_report,
        "json_summary": {
            "expected_currency_dollars": expected_currency,
            "unexpected_stray_dollars": unexpected_count,
        },
    }
    if ns.json_out:
        Path(ns.json_out).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"\nReport written to {ns.json_out}")

    ok = not (static_errors or render_errors or unexpected_strays)
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
