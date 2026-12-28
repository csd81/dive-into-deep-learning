#!/usr/bin/env python3
"""Convert this repo's book Markdown into Quarto .qmd for the d2l-neu TeX path.

The repository Markdown was derived from the HTML edition and uses GitHub
conventions that differ from what Quarto/LaTeX needs:

* GitHub-escaped math (``\\_``, ``\\\\,``, ``\\Vert`` ...) must be unescaped
  for Pandoc's LaTeX writer (the same conversion as tools/render_pdf).
* HTML anchors ``<a id="...">`` become LaTeX labels; heading anchors become
  Quarto heading IDs ``{#label}``.
* ``<p align="right">(3.6.1)</p>`` equation numbers become ``\\tag*{(3.6.1)}``
  inside the preceding display equation.
* Internal links ``file.md#anchor`` / ``#anchor`` become Quarto cross-file
  links to the new labels; links into other books are reduced to their text.
* Labels are prefixed with the source file stem because headings such as
  ``summary``/``exercises`` repeat across chapters.
"""
from __future__ import annotations

import re
from pathlib import Path

ASCII_PUNCT = set('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~')

FENCE_RE = re.compile(r'^\s{0,3}(`{3,}|~{3,})(.*)$')
ANCHOR_TAG_RE = re.compile(r'<a\s+id="([^"]+)"(?:\s+name="[^"]*")?\s*></a>')
HEADING_ANCHOR_RE = re.compile(
    r'^(#{1,6})(\s+)(.*?)\s*<a\s+id="([^"]+)"(?:\s+name="[^"]*")?\s*></a>\s*$')
HEADING_RE = re.compile(r'^(#{1,6})\s+(.*)$')
ANCHOR_ONLY_RE = re.compile(
    r'^\s*<a\s+id="([^"]+)"(?:\s+name="[^"]*")?\s*></a>\s*$')
ALIGN_NUM_RE = re.compile(r'^\s*<p\s+align="right">\s*\((.*?)\)\s*</p>\s*$')


def github_math_to_tex(t: str) -> str:
    """Undo GitHub's Markdown preprocessing of TeX math (ported from
    tools/render_pdf/build.py)."""
    out: list[str] = []
    i, L = 0, len(t)
    while i < L:
        if t[i] != '\\':
            out.append(t[i])
            i += 1
            continue
        j = i
        while j < L and t[j] == '\\':
            j += 1
        n = j - i
        c = t[j] if j < L else None
        if n == 1:
            if c in ('_', '[', ']'):
                out.append(c)
                i = j + 1
            else:
                out.append('\\')
                i = j
        else:
            if c == '\n':
                out.append('\\\\')
                i = j + 1
            elif c is not None and (c in (' ', '\t') or c.isdigit()):
                if n == 2:
                    out.append('\\\\')
                else:
                    out.append('\\' * ((n + 1) // 2))
                i = j + 1
            elif c is not None and c in ASCII_PUNCT:
                out.append('\\' * (n // 2) + c)
                i = j + 1
            else:
                out.append('\\' * ((n + 1) // 2))
                i = j
    return ''.join(out)


def _is_escaped(s: str, i: int) -> bool:
    bs = 0
    j = i - 1
    while j >= 0 and s[j] == '\\':
        bs += 1
        j -= 1
    return bs % 2 == 1


class ConversionContext:
    def __init__(self, files: dict[str, str]):
        # files: stem -> markdown text
        self.files = files
        self.stems = set(files)
        self.anchors: dict[str, set[str]] = {}
        for stem, text in files.items():
            self.anchors[stem] = set(ANCHOR_TAG_RE.findall(text))
        self.unresolved_links: list[tuple[str, str]] = []

    @staticmethod
    def label(stem: str, anchor: str) -> str:
        return f'{stem}--{anchor}'


def _raw_label_block(label: str) -> str:
    return '```{=latex}\n\\phantomsection\\label{' + label + '}\n```'


def _raw_label_inline(label: str) -> str:
    return '`\\phantomsection\\label{' + label + '}`{=latex}'


def _preprocess_lines(lines: list[str], stem: str, ctx: ConversionContext) -> list[str]:
    """Line-level pass: fences, headings, anchors, display equations."""
    out: list[str] = []
    n = len(lines)
    i = 0
    fence: str | None = None
    anon_heading = 0
    while i < n:
        line = lines[i]
        m = FENCE_RE.match(line)
        if fence is not None:
            out.append(line)
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) and not m.group(2).strip():
                fence = None
            i += 1
            continue
        if m:
            fence = m.group(1)
            out.append(line)
            i += 1
            continue

        hm = HEADING_ANCHOR_RE.match(line)
        if hm:
            hashes, _, text, anchor = hm.groups()
            text = text.rstrip()
            out.append(f'{hashes} {text} {{#{ctx.label(stem, anchor)}}}')
            i += 1
            continue

        hm = HEADING_RE.match(line)
        if hm:
            hashes, text = hm.groups()
            if '{#' not in text:
                anon_heading += 1
                out.append(f'{hashes} {text.rstrip()} {{#{stem}--h{anon_heading}}}')
            else:
                out.append(line)
            i += 1
            continue

        am = ANCHOR_ONLY_RE.match(line)
        if am:
            out.append(_raw_label_block(ctx.label(stem, am.group(1))))
            i += 1
            continue

        stripped = line.strip()
        # Display math blocks; optionally move the following (N) into \tag*.
        if stripped.startswith('$$'):
            if len(stripped) > 4 and stripped.endswith('$$'):
                block_end = i
            else:
                j = i + 1
                while j < n and not lines[j].strip().endswith('$$'):
                    j += 1
                block_end = j if j < n else -1
            if block_end >= 0:
                block = lines[i:block_end + 1]
                # Look ahead for the equation number paragraph.
                k = block_end + 1
                while k < n and not lines[k].strip():
                    k += 1
                num = None
                if k < n:
                    nm = ALIGN_NUM_RE.match(lines[k])
                    if nm:
                        num = nm.group(1).strip()
                if num is not None:
                    close = block[-1].rstrip()
                    if close.strip() == '$$':
                        indent = close[:-2]
                        block[-1] = indent + f'\\tag*{{({num})}}$$'
                    else:
                        block[-1] = close[:-2].rstrip() + f' \\tag*{{({num})}}$$'
                    i = k + 1
                else:
                    i = block_end + 1
                out.extend(block)
                continue

        if ALIGN_NUM_RE.match(line):
            # The 12 inline display-style equations followed by a number:
            # promote the previous $...$ line to a display equation with \tag*.
            num = ALIGN_NUM_RE.match(line).group(1).strip()
            fixed = False
            for q in range(len(out) - 1, -1, -1):
                prev = out[q]
                if not prev.strip():
                    continue
                pm = re.match(r'^(\s*)\$((?!\$).*)\$\s*$', prev)
                if pm and not prev.lstrip().startswith('$$'):
                    indent, body = pm.groups()
                    out[q] = indent + '$$' + body + f' \\tag*{{({num})}}' + '$$'
                    fixed = True
                break
            if not fixed:
                out.append('```{=latex}\n\\begin{flushright}(' + num + ')\\end{flushright}\n```')
            i += 1
            continue

        out.append(line)
        i += 1

    # Pandoc needs a blank line before an ATX heading or fenced block that
    # follows prose directly (our source has e.g. "text.\n### Heading").
    # Track code fences so lines inside code blocks are never touched (a
    # Python comment "# ..." is not a Markdown heading).
    fixed: list[str] = []
    k = 0
    fence: str | None = None
    while k < len(out):
        line = out[k]
        fm = FENCE_RE.match(line)
        if fence is not None:
            fixed.append(line)
            if fm and fm.group(1)[0] == fence[0] and len(fm.group(1)) >= len(fence) and not fm.group(2).strip():
                fence = None
            k += 1
            continue
        if line.strip() == '```{=latex}':
            if fixed and fixed[-1].strip():
                fixed.append('')
            while k < len(out):
                fixed.append(out[k])
                if out[k].strip() == '```' and fixed[-2].strip() != '```{=latex}':
                    k += 1
                    break
                k += 1
            fixed.append('')
            continue
        if fm:
            if fixed and fixed[-1].strip():
                fixed.append('')
            fence = fm.group(1)
            fixed.append(line)
            k += 1
            continue
        if re.match(r'^#{1,6} ', line):
            if fixed and fixed[-1].strip():
                fixed.append('')
            fixed.append(line)
            k += 1
            continue
        fixed.append(line)
        k += 1
    return fixed


def _brace_end(s: str, start: int) -> int:
    """Index just after the balanced group starting at s[start] == '{'."""
    depth = 0
    i = start
    while i < len(s):
        c = s[i]
        if c == '\\':
            i += 2
            continue
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def _old_matrix_to_env(tex: str) -> str:
    """Replace plain-TeX \\matrix{...} by \\begin{matrix}...\\end{matrix}."""
    out: list[str] = []
    i = 0
    while True:
        m = re.search(r'\\matrix\s*\{', tex[i:])
        if not m:
            out.append(tex[i:])
            break
        start = i + m.start()
        brace = i + m.end() - 1
        end = _brace_end(tex, brace)
        if end < 0:
            out.append(tex[i:])
            break
        out.append(tex[i:start])
        out.append('\\begin{matrix}' + tex[brace + 1:end - 1] + '\\end{matrix}')
        i = end
    return ''.join(out)


def _normalize_scripts(tex: str) -> str:
    """Brace unbraced sub/superscripts whose token is a command (with args),
    e.g. ``_\\mathcal{D}`` -> ``_{\\mathcal{D}}`` and ``^\\top`` ->
    ``^{\\top}``; amsmath/unicode-math rejects some unbraced forms."""
    out: list[str] = []
    i = 0
    n = len(tex)
    while i < n:
        c = tex[i]
        if c in '_^' and not _is_escaped(tex, i) and i + 1 < n and tex[i + 1] != '{':
            j = i + 1
            if tex[j] == '\\':
                k = j + 1
                if k < n and tex[k].isalpha():
                    while k < n and tex[k].isalpha():
                        k += 1
                else:
                    k += 1
                # Consume consecutive brace arguments (e.g. \mathcal{D}).
                while k < n and tex[k] == '{':
                    e = _brace_end(tex, k)
                    if e < 0:
                        break
                    k = e
                token = tex[j:k]
                out.append(c + '{' + token + '}')
                i = k
                continue
            elif tex[j].isalnum():
                out.append(c + '{' + tex[j] + '}')
                i = j + 1
                continue
        out.append(c)
        i += 1
    return ''.join(out)


def _convert_math(content: str) -> str:
    out = github_math_to_tex(content)
    # GitHub's Markdown-friendly math aliases; plain LaTeX/amsmath has no
    # \lt / \gt (MathJax does).
    out = re.sub(r'\\lt(?![A-Za-z])', '<', out)
    out = re.sub(r'\\gt(?![A-Za-z])', '>', out)
    out = _old_matrix_to_env(out)
    out = _normalize_scripts(out)
    return out


def _find_matching(s: str, start: int, open_ch: str, close_ch: str) -> int:
    """Index of the closing delimiter matching s[start] == open_ch."""
    depth = 0
    i = start
    n = len(s)
    while i < n:
        c = s[i]
        if c == '\\':
            i += 2
            continue
        if c == '`':
            # skip inline code spans
            j = i
            while j < n and s[j] == '`':
                j += 1
            run = s[i:j]
            k = s.find(run, j)
            if k >= 0:
                i = k + len(run)
                continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _rewrite_url(url: str, stem: str, ctx: ConversionContext) -> str | None:
    if url.startswith(('http://', 'https://', 'mailto:')):
        return url
    if url.startswith('#'):
        anchor = url[1:]
        if anchor in ctx.anchors.get(stem, set()):
            return '#' + ctx.label(stem, anchor)
        ctx.unresolved_links.append((stem, url))
        return None
    path, _, frag = url.partition('#')
    if path.endswith('.md'):
        target = Path(path).name[:-3]
        if target in ctx.stems:
            if frag:
                if frag in ctx.anchors.get(target, set()):
                    return '#' + ctx.label(target, frag)
                ctx.unresolved_links.append((stem, url))
                return None
            return target + '.qmd'
        # Link into a different book / skipped file: keep the text.
        ctx.unresolved_links.append((stem, url))
        return None
    if path.endswith('.qmd'):
        target = Path(path).name[:-4]
        if target in ctx.stems:
            if frag and frag in ctx.anchors.get(target, set()):
                return '#' + ctx.label(target, frag)
            return target + '.qmd'
        return None
    return url


def _inline_scan(s: str, stem: str, ctx: ConversionContext, in_alt: bool = False) -> str:
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == '`':
            j = i
            while j < n and s[j] == '`':
                j += 1
            run = s[i:j]
            k = s.find(run, j)
            if k < 0:
                out.append(s[i:])
                break
            out.append(s[i:k + len(run)])
            i = k + len(run)
            continue
        if c == '\\' and i + 1 < n:
            out.append(s[i:i + 2])
            i += 2
            continue
        if c == '$':
            if s.startswith('$$', i):
                j = i + 2
                while True:
                    k = s.find('$$', j)
                    if k < 0:
                        out.append('$$')
                        i += 2
                        break
                    if _is_escaped(s, k):
                        j = k + 2
                        continue
                    out.append('$$' + _convert_math(s[i + 2:k]) + '$$')
                    i = k + 2
                    break
                continue
            # inline math: closing $ before end of line
            j = i + 1
            close = -1
            while j < n and s[j] != '\n':
                if s[j] == '$' and not _is_escaped(s, j):
                    close = j
                    break
                j += 1
            if close < 0:
                out.append('$')
                i += 1
                continue
            out.append('$' + _convert_math(s[i + 1:close]) + '$')
            i = close + 1
            continue
        if s.startswith('<span></span>', i):
            i += len('<span></span>')
            continue
        if c == '<':
            m = ANCHOR_TAG_RE.match(s, i)
            if m:
                out.append(_raw_label_inline(ctx.label(stem, m.group(1))))
                i = m.end()
                continue
        if s.startswith('![', i):
            eb = _find_matching(s, i + 1, '[', ']')
            if eb != -1 and eb + 1 < n and s[eb + 1] == '(':
                ep = _find_matching(s, eb + 1, '(', ')')
                if ep != -1:
                    alt = s[i + 2:eb]
                    url = s[eb + 2:ep]
                    out.append('![' + _inline_scan(alt, stem, ctx, in_alt=True) + '](' + url + ')')
                    i = ep + 1
                    continue
        if c == '[' and not in_alt:
            eb = _find_matching(s, i, '[', ']')
            if eb != -1 and eb + 1 < n and s[eb + 1] == '(':
                ep = _find_matching(s, eb + 1, '(', ')')
                if ep != -1:
                    text = _inline_scan(s[i + 1:eb], stem, ctx, in_alt=True)
                    raw_url = s[eb + 2:ep].strip()
                    new_url = _rewrite_url(raw_url, stem, ctx)
                    if new_url is None:
                        out.append(text)
                    else:
                        out.append('[' + text + '](' + new_url + ')')
                    i = ep + 1
                    continue
        out.append(c)
        i += 1
    return ''.join(out)


def _inline_document(text: str, stem: str, ctx: ConversionContext) -> str:
    lines = text.split('\n')
    out: list[str] = []
    buf: list[str] = []
    fence: str | None = None

    def flush() -> None:
        if buf:
            out.append(_inline_scan('\n'.join(buf), stem, ctx))
            buf.clear()

    for line in lines:
        m = FENCE_RE.match(line)
        if fence is None:
            if m:
                flush()
                fence = m.group(1)
                out.append(line)
            else:
                buf.append(line)
        else:
            out.append(line)
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) and not m.group(2).strip():
                fence = None
    flush()
    return '\n'.join(out)


def convert_markdown(text: str, stem: str, ctx: ConversionContext) -> str:
    # Normalise line endings and strip any CR artefacts.
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    lines = text.split('\n')
    lines = _preprocess_lines(lines, stem, ctx)
    text = '\n'.join(lines)
    text = _inline_document(text, stem, ctx)
    return text
