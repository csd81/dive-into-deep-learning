#!/usr/bin/env python3
"""Render this repo's book Markdown with d2l-neu's TeX pipeline.

Pipeline (standalone copy of d2l-neu's PDF path):

  repo Markdown  --convert-->  .qmd files
       -> quarto render --to latex     (d2l-neu preamble, fonts, SVG filter)
       -> fix_latex.py                 (standalone LaTeX fixups)
       -> xelatex x3                   (TinyTeX/system TeX)

Unlike d2l-neu's own gen_pdf.py (which reads d2l-neu's chapter_* sources and
its _quarto.yml), this script reads the Markdown files in this repository's
``book *`` directories, so newly written chapters are included automatically.

Usage:
    python3 tools/d2l_neu_tex/render.py            # all four books
    python3 tools/d2l_neu_tex/render.py 3          # book 3 only
    python3 tools/d2l_neu_tex/render.py "book 3 language models"
    python3 tools/d2l_neu_tex/render.py 3 --tex-only

Environment:
    D2L_TEX_BUILD     build root (default /tmp/d2l-neu-tex)
    QUARTO            quarto binary (default: quarto on PATH)
    XELATEX           xelatex binary (default: xelatex on PATH, ~/.TinyTeX, ...)
    CHROME_BIN        currently unused (kept for parity with render_pdf)
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from md_to_qmd import ConversionContext, convert_markdown, FENCE_RE  # noqa: E402
import fix_latex  # noqa: E402

ASSETS = HERE / 'd2l_neu'
BUILD = Path(os.environ.get('D2L_TEX_BUILD', '/tmp/d2l-neu-tex'))
OUTDIR = REPO / 'pdf'
SKIP_FILES = {'13_references.md'}

BOOKS = {
    'book 1 basics': ('Basics', 'book1-basics'),
    'book 2 advanced': ('Advanced', 'book2-advanced'),
    'book 3 language models': ('Language Models', 'book3-language-models'),
    'book 4 math': ('Mathematics for Deep Learning', 'book4-mathematics'),
}


def order_key(path: Path):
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


def resolve_books(args: list[str]) -> list[Path]:
    if not args:
        return [REPO / d for d in BOOKS]
    out: list[Path] = []
    for a in args:
        if a in BOOKS:
            out.append(REPO / a)
            continue
        if a.isdigit():
            matches = [d for d in BOOKS if d.startswith(f'book {a} ')]
            if matches:
                out.append(REPO / matches[0])
                continue
        p = Path(a)
        if not p.is_absolute():
            p = (REPO / a) if (REPO / a).is_dir() else (Path.cwd() / a)
        if p.is_dir():
            out.append(p)
        else:
            raise SystemExit(f'ERROR: unknown book {a!r}')
    return out


def find_quarto() -> str:
    q = os.environ.get('QUARTO') or shutil.which('quarto')
    if not q:
        raise SystemExit('ERROR: quarto not found (set QUARTO)')
    return q


def find_xelatex() -> str:
    for cand in [os.environ.get('XELATEX'), shutil.which('xelatex'),
                 str(Path.home() / '.TinyTeX/bin/x86_64-linux/xelatex'),
                 '/usr/local/texlive/bin/xelatex']:
        if cand and (Path(cand).is_file() or shutil.which(cand)):
            return cand
    raise SystemExit('ERROR: xelatex not found (set XELATEX)')


def sync_static(proj: Path) -> None:
    (proj / 'static').mkdir(parents=True, exist_ok=True)
    shutil.copytree(ASSETS / 'static' / 'fonts', proj / 'static' / 'fonts',
                    dirs_exist_ok=True)
    shutil.copy2(ASSETS / 'static' / 'd2l-preamble.tex', proj / 'static' / 'd2l-preamble.tex')
    shutil.copy2(ASSETS / '_svg-to-pdf.lua', proj / '_svg-to-pdf.lua')


def sync_images(shared_img: Path) -> None:
    src = REPO / 'img'
    shared_img.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if not p.is_file():
            continue
        dst = shared_img / p.name
        if not dst.exists() or dst.stat().st_size != p.stat().st_size or \
                dst.stat().st_mtime < p.stat().st_mtime:
            shutil.copy2(p, dst)


def _svg_one(args: tuple[str, str]) -> tuple[str, str | None]:
    src, dst = args
    try:
        import cairosvg
        cairosvg.svg2pdf(url=src, write_to=dst)
        return (src, None)
    except Exception as e:  # noqa: BLE001
        exe = shutil.which('rsvg-convert')
        if exe:
            try:
                subprocess.run([exe, '-f', 'pdf', '-o', dst, src], check=True,
                               capture_output=True)
                return (src, None)
            except Exception as e2:  # noqa: BLE001
                return (src, str(e2))
        return (src, str(e))


def ensure_svg_pdfs(shared_img: Path) -> None:
    todo: list[tuple[str, str]] = []
    for svg in sorted(shared_img.glob('*.svg')):
        pdf = svg.with_suffix('.pdf')
        if not pdf.exists() or svg.stat().st_mtime > pdf.stat().st_mtime:
            todo.append((str(svg), str(pdf)))
    if not todo:
        return
    print(f'  Converting {len(todo)} SVG images to PDF...')
    t0 = time.time()
    failures: list[tuple[str, str]] = []
    workers = min(4, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (src, err) in enumerate(ex.map(_svg_one, todo), 1):
            if err:
                failures.append((src, err))
            if k % 200 == 0:
                print(f'    {k}/{len(todo)}')
    print(f'  SVG conversion done in {time.time() - t0:.1f}s, failures: {len(failures)}')
    for src, err in failures[:10]:
        print(f'    WARN SVG failed: {Path(src).name}: {err[:120]}')


def write_quarto_yml(proj: Path, title: str, slug: str, qmds: list[str]) -> None:
    chapters = '\n'.join(f'    - {q}' for q in ['index.qmd'] + qmds)
    yml = f"""project:
  type: book
  output-dir: _pdf

book:
  title: "Dive into Deep Learning: {title}"
  output-file: "{slug}"
  chapters:
{chapters}

number-sections: true

filters:
  - _svg-to-pdf.lua

format:
  latex:
    pdf-engine: xelatex
    documentclass: book
    fontsize: 10pt
    classoption:
      - twoside
      - openright
    mainfont: "SourceSerif4"
    mainfontoptions:
      - Path=static/fonts/
      - Extension=.ttf
      - UprightFont=*-Regular
      - BoldFont=*-Bold
      - ItalicFont=*-Italic
    sansfont: "SourceSans3"
    sansfontoptions:
      - Path=static/fonts/
      - Extension=.ttf
      - UprightFont=*-Regular
      - BoldFont=*-Bold
      - ItalicFont=*-Italic
    monofont: "Inconsolata"
    monofontoptions:
      - Path=static/fonts/
      - Extension=.ttf
      - UprightFont=*-Regular
      - BoldFont=*-Bold
      - Scale=0.9
    geometry:
      - paperwidth=7in
      - paperheight=10in
      - inner=0.8in
      - outer=0.65in
      - top=0.8in
      - bottom=0.85in
      - twoside
    linkcolor: "NavyBlue"
    citecolor: "NavyBlue"
    urlcolor: "NavyBlue"
    include-in-header: static/d2l-preamble.tex
    toc: true
    toc-depth: 2
    code-block-bg: "#f2f2f2"
    fig-pos: "htbp"
    keep-tex: true
    latex-auto-install: false

execute:
  enabled: false
"""
    (proj / '_quarto.yml').write_text(yml, encoding='utf-8')


def build_project(book_dir: Path, book_slug: str, title: str, shared_img: Path,
                  tex_only: bool, out_dir: Path) -> bool:
    proj = BUILD / book_slug
    proj.mkdir(parents=True, exist_ok=True)
    print(f'\n=== {book_dir.name} ({title}) -> {proj} ===')

    md_files = [p for p in sorted(book_dir.glob('*.md'), key=order_key)
                if p.name not in SKIP_FILES]
    print(f'  {len(md_files)} markdown files')

    sources: dict[str, str] = {}
    for p in md_files:
        sources[p.stem] = p.read_text(encoding='utf-8')
    ctx = ConversionContext(sources)

    sync_static(proj)
    sync_images(shared_img)
    ensure_svg_pdfs(shared_img)
    link = proj / 'img'
    if link.is_symlink() or link.exists():
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.is_dir():
            shutil.rmtree(link)
    link.symlink_to(shared_img)

    qmds: list[str] = []
    for stem, text in sources.items():
        qmd = convert_markdown(text, stem, ctx)
        (proj / f'{stem}.qmd').write_text(qmd, encoding='utf-8')
        qmds.append(f'{stem}.qmd')
    print(f'  wrote {len(qmds)} .qmd files')

    # Minimal title-page index.qmd (removed by fix_latex.py after Quarto).
    index = f'---\ntitle: "Dive into Deep Learning: {title}"\n---\n'
    (proj / 'index.qmd').write_text(index, encoding='utf-8')

    write_quarto_yml(proj, title, book_slug, qmds)

    if ctx.unresolved_links:
        print(f'  {len(ctx.unresolved_links)} links stripped/unresolved '
              f'(e.g. {ctx.unresolved_links[:3]})')

    quarto = find_quarto()
    env = os.environ.copy()
    xelatex = find_xelatex()
    env['PATH'] = str(Path(xelatex).parent) + os.pathsep + env.get('PATH', '')

    print('  Running quarto render --to latex...')
    t0 = time.time()
    log = proj / 'quarto_render.log'
    with log.open('w', encoding='utf-8') as lf:
        proc = subprocess.run([quarto, 'render', '--to', 'latex'], cwd=proj,
                              stdout=lf, stderr=subprocess.STDOUT, env=env)
    if proc.returncode != 0:
        print(f'  ERROR: quarto render failed (rc={proc.returncode}); see {log}')
        print('  ' + '\n  '.join(log.read_text(encoding='utf-8', errors='replace').splitlines()[-12:]))
        return False
    print(f'  quarto done in {time.time() - t0:.1f}s')

    tex_candidates = sorted(proj.glob(f'_pdf/book-latex/{book_slug}.tex'))
    if not tex_candidates:
        tex_candidates = sorted(proj.glob('_pdf/book-latex/*.tex'))
    if not tex_candidates:
        print('  ERROR: no generated .tex found')
        return False
    tex_src = tex_candidates[0]
    tex = proj / f'{book_slug}.tex'
    shutil.copy2(tex_src, tex)
    content = tex.read_text(encoding='utf-8')
    content = fix_latex.fix_all(content)
    tex.write_text(content, encoding='utf-8')
    print(f'  wrote {tex.name} ({len(content) / 1e6:.1f} MB)')

    if tex_only:
        return True

    print('  Running xelatex x3...')
    t0 = time.time()
    for pass_no in (1, 2, 3):
        with (proj / f'xelatex.{pass_no}.log').open('w', encoding='utf-8') as lf:
            proc = subprocess.run([xelatex, '-interaction=nonstopmode', tex.name],
                                  cwd=proj, stdout=lf, stderr=subprocess.STDOUT)
        if pass_no == 1 and proc.returncode != 0:
            logtxt = (proj / f'xelatex.1.log').read_text(encoding='utf-8', errors='replace')
            errs = [l for l in logtxt.splitlines() if l.startswith('!')]
            print(f'  xelatex pass 1 rc={proc.returncode}; {len(errs)} errors')
            for e in errs[:10]:
                print('    ' + e)
            if not (proj / f'{book_slug}.pdf').exists():
                return False
    pdf = proj / f'{book_slug}.pdf'
    if not pdf.exists():
        print('  ERROR: xelatex produced no PDF')
        return False
    print(f'  xelatex done in {time.time() - t0:.1f}s')

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f'{book_slug}.pdf'
    shutil.copy2(pdf, out)
    # Also keep the fixed .tex next to the PDF for inspection.
    shutil.copy2(tex, out_dir / f'{book_slug}.tex')
    pages = '?'
    if shutil.which('pdfinfo'):
        info = subprocess.run(['pdfinfo', str(out)], capture_output=True, text=True).stdout
        m = re.search(r'Pages:\s+(\d+)', info)
        if m:
            pages = m.group(1)
    print(f'  -> {out.relative_to(REPO) if out.is_relative_to(REPO) else out} '
          f'({pages} pages, {out.stat().st_size / 1e6:.1f} MB)')
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('books', nargs='*', help='book numbers (1-4), directory names, or omit for all')
    ap.add_argument('--tex-only', action='store_true', help='stop after generating the .tex')
    ap.add_argument('--out-dir', type=Path, default=OUTDIR, help='PDF output directory')
    ns = ap.parse_args()

    books = resolve_books(ns.books)
    BUILD.mkdir(parents=True, exist_ok=True)
    shared_img = BUILD / 'img'
    ok = True
    for book_dir in books:
        title, slug = BOOKS.get(book_dir.name)
        if not title:
            title = re.sub(r'^book\s+\d+\s+', '', book_dir.name).title()
            slug = 'book-' + re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')
        ok &= build_project(book_dir, slug, title, shared_img, ns.tex_only, ns.out_dir)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
