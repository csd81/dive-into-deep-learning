# Render the four books to PDF

Dependencies: `pandoc` (3.x), Node.js (with npm), Google Chrome, and Python
packages `PyMuPDF` (`fitz`).

```bash
python3 tools/render_pdf/build.py
```

Outputs are written to `pdf/`:

- `pdf/book1-basics.pdf`
- `pdf/book2-advanced.pdf`
- `pdf/book3-language-models.pdf`
- `pdf/book4-mathematics.pdf`

Intermediate HTML and raw PDFs go to `/tmp/d2l-pdf-build` (override with the
`D2L_PDF_BUILD` environment variable). On first run, the script installs
`mathjax-full@3.2.2` into that build directory with npm. Set `CHROME_BIN` if
`google-chrome` is not on your `PATH`.
