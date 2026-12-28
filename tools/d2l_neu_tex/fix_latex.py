#!/usr/bin/env python3
"""Post-process the Quarto-generated LaTeX for our book Markdown.

Adapted from d2l-neu's tools/fix_latex.py (commit f228564), keeping the
LaTeX-level fixups that apply to any book built with its preamble:

* Roman page numbering after ``\\begin{document}``.
* Drop the standalone (index.qmd) landing chapter emitted for the title page.
* Show subsections in the TOC (``tocdepth`` 2).
* d2l-neu's display fixes: wrap wide ``\\includegraphics`` in
  ``\\pandocbounded``, cap side-by-side figures, add break points in long
  ``\\texttt`` and normalise quotes/dashes in headings and captions.

Usage:
    python3 tools/d2l_neu_tex/fix_latex.py <tex_file>
"""
from __future__ import annotations

import re
import sys


def add_frontmatter_page_numbering(content: str) -> str:
    pattern = re.compile(r'(?m)^(?P<indent>[ \t]*)\\begin\{document\}[ \t]*$')
    match = pattern.search(content)
    if match is None:
        raise ValueError('No standalone \\begin{document} command found')
    replacement = (f'{match.group("indent")}\\begin{{document}}\n'
                   f'{match.group("indent")}\\pagenumbering{{roman}}')
    return content[:match.start()] + replacement + content[match.end():]


def drop_landing_chapter(content: str) -> str:
    """Remove the empty title-page chapter generated from index.qmd."""
    # Quarto puts \mainmatter, then the landing chapter (whose title may wrap
    # over lines), then the first real qmd chapter.  index.qmd has no body, so
    # removing the \chapter{...}\label{...} is enough.
    if '% landing page removed' in content:
        return content
    main = re.search(r'(?m)^\\mainmatter[ \t]*$', content)
    if not main:
        return content
    tail = content[main.end():]
    m = re.search(r'\\chapter\{(?:[^{}]|\{[^{}]*\})*\}(?:\s*\\label\{[^}]*\})?',
                  tail, re.S)
    if m:
        start = main.end() + m.start()
        return content[:start] + '% landing page removed\n' + content[main.end() + m.end():]
    return content


def fix_display(content: str) -> str:
    # Phase 11: wrap wide \includegraphics and cap side-by-side pairs
    content = re.sub(
        r'(?<!\\pandocbounded\{)(\\includegraphics\[width=[0-9.]+in[^\]]*\]\{[^}]+\})',
        r'\\pandocbounded{\1}', content)
    content = re.sub(
        r'(?m)^(\\pandocbounded\{\\includegraphics\[)([^\]]*\]\{[^}]+\}\})\n'
        r'(\\pandocbounded\{\\includegraphics\[)([^\]]*\]\{[^}]+\}\})$',
        r'\\includegraphics[width=0.48\\linewidth,\2\\hfill\n'
        r'\\includegraphics[width=0.48\\linewidth,\4',
        content)

    # Phase 12: allow line breaks in long \texttt
    def _break_texttt(m: re.Match[str]) -> str:
        inner = re.sub(r'([./,(])(?=[A-Za-z0-9_<])', r'\1\\allowbreak{}', m.group(1))
        return f'\\texttt{{{inner}}}'

    content = re.sub(r'\\texttt\{([^{}\n]{25,})\}', _break_texttt, content)

    # Phase 9: normalise smart punctuation in headings and captions
    lines = content.split('\n')
    for i, l in enumerate(lines):
        for cmd in ['\\chapter{', '\\chapter*{', '\\section{', '\\subsection{',
                    '\\subsubsection{', '\\caption{']:
            if l.startswith(cmd):
                l = l.replace('\u2018', "'").replace('\u2019', "'")
                l = l.replace('\u201c', '``').replace('\u201d', "''")
                l = l.replace('\u2013', '--').replace('\u2014', '---')
                lines[i] = l
                break
    return '\n'.join(lines)


def ensure_textbar(content: str) -> str:
    """Pandoc turns literal '|' in text into \\textbar.  fontspec's TU
    encoding defines it as a text symbol command that needs a brace group
    or a delimiter; ``\\textbar`` directly followed by a Devanagari glyph
    fails with "Undefined control sequence".  Always write ``\\textbar{}``."""
    return re.sub(r'\\textbar(?![{A-Za-z])', r'\\textbar{}', content)


def fix_all(content: str) -> str:
    content = ensure_textbar(content)
    content = add_frontmatter_page_numbering(content)
    content = drop_landing_chapter(content)
    content = content.replace('\\setcounter{tocdepth}{1}', '\\setcounter{tocdepth}{2}')
    content = fix_display(content)
    return content


def main() -> int:
    if len(sys.argv) < 2:
        print('Usage: python fix_latex.py <tex_file>')
        return 1
    tex = sys.argv[1]
    with open(tex, encoding='utf-8') as f:
        content = f.read()
    content = fix_all(content)
    with open(tex, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f'Post-processed {tex}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
