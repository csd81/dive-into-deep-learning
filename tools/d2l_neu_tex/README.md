# d2l-neu TeX renderer (standalone)

This directory vendors the TeX/PDF renderer path from
[`smolix/d2l-neu`](https://github.com/smolix/d2l-neu) (commit `f228564`) and
adapts its input stage to this repository's Markdown, so the books can be
built without the `d2l-neu` checkout:

```
repo book Markdown (*.md)
  -> md_to_qmd.py  (GitHub math/anchors/links -> Quarto .qmd)
  -> quarto render --to latex   (d2l-neu preamble, fonts, SVG filter)
  -> fix_latex.py               (LaTeX fixups adapted from d2l-neu)
  -> xelatex x3
  -> pdf/<book>.pdf + pdf/<book>.tex
```

Unlike `d2l-neu`'s own `gen_pdf.py` (which reads d2l-neu's `chapter_*`
sources and `_quarto.yml`), this renderer reads **all** `.md` files in the
selected `book *` directory in numeric order, so newly written chapters are
included automatically.

## Usage

Run from the repository root:

```bash
# One book (number 1-4)
python3 tools/d2l_neu_tex/render.py 3

# One book by directory name
python3 tools/d2l_neu_tex/render.py "book 3 language models"

# Several books in one run
python3 tools/d2l_neu_tex/render.py 1 3

# All four books
python3 tools/d2l_neu_tex/render.py
```

Each book is rendered to its own PDF (there is no single combined-volume PDF):

- `pdf/book1-basics.pdf` + `pdf/book1-basics.tex`
- `pdf/book2-advanced.pdf` + `pdf/book2-advanced.tex`
- `pdf/book3-language-models.pdf` + `pdf/book3-language-models.tex`
- `pdf/book4-mathematics.pdf` + `pdf/book4-mathematics.tex`

Options:

```bash
# Stop after generating the fixed .tex (skip XeLaTeX)
python3 tools/d2l_neu_tex/render.py 3 --tex-only

# Write outputs into another directory
python3 tools/d2l_neu_tex/render.py 3 --out-dir /path/to/out
```

The generated `.qmd` files, Quarto LaTeX output, and xelatex logs stay in
`/tmp/d2l-neu-tex/<book-slug>/` (override the build root with
`D2L_TEX_BUILD=/path`).

## Requirements

- Quarto (`quarto` on `PATH`, or `QUARTO=/path/to/quarto`)
- XeLaTeX (`xelatex` on `PATH`, or `XELATEX=...`; `~/.TinyTeX/bin/x86_64-linux/xelatex`
  is also found automatically)
- Python `cairosvg` (or `rsvg-convert` on `PATH`) for SVG → PDF figures

## What was copied from d2l-neu

| File | Role |
| --- | --- |
| `d2l_neu/static/d2l-preamble.tex` | LaTeX preamble (verbatim, commit `f228564`) |
| `d2l_neu/static/fonts/` | SourceSerif4 / SourceSans3 / Inconsolata + fallback font subsets (verbatim) |
| `d2l_neu/_svg-to-pdf.lua` | Pandoc filter switching `.svg` to pre-converted `.pdf` (verbatim) |
| `fix_latex.py` | Adapted from `tools/fix_latex.py`: page numbering, landing-page removal, TOC depth, wide figure/code fixes |
| `render.py` | New standalone driver replacing `gen_pdf.py` + `build_one_pdf.sh` + `build_part_pdfs.py` |
| `md_to_qmd.py` | New adapter from this repo's GitHub Markdown to Quarto `.qmd` |

`md_to_qmd.py` handles the differences between this repo's Markdown and
Quarto:

- unescapes GitHub math (`\_`, `\\,`, `\lt`/`\gt`, etc.), converts plain-TeX
  `\matrix{...}` to the `matrix` environment, and braces unbraced scripts
  (`_\mathcal{D}`, `^\top`)
- turns `<a id="...">` anchors into prefixed LaTeX labels
  (`<file-stem>--<anchor>`) and heading anchors into Quarto `{#id}` labels
- turns `<p align="right">(3.6.1)</p>` into `\tag*{(3.6.1)}` on the equation
- rewrites internal `file.md#anchor` links to the new labels; links into
  other books become plain text
- converts SVG figures to PDF once into a shared build image directory
