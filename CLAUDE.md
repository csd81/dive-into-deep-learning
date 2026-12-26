# GitHub LaTeX Rules

These Markdown files are rendered on GitHub blob pages. GitHub first parses Markdown, then renders math client-side with a restricted MathJax preset (`math-renderer` elements). Several errors are caused by the Markdown pass, not by MathJax itself.

## 1. Disallowed macros

GitHub rejects these macros outright (error: `The following macros are not allowed: ...`):

`DeclareMathOperator`, `DeclarePairedDelimiters`, `renewtagform`, `newtagform`, `colorbox`, `fcolorbox`, `hphantom`, `vphantom`, `phantom`, `operatorname`, `Newextarrow`, `definecolor`, `mathchoice`, `unicode`, `mmlToken`.

Also unsupported: `\tag` inside display math.

Replacements:
- `\operatorname{foo}` -> `\mathrm{foo}`; `\operatorname*{foo}_{...}` -> `\mathop{\mathrm{foo}}_{...}`.
- `\phantom{-}`, `\vphantom{...}`, `\hphantom{...}` -> explicit spacing such as `\hspace{0.5em}`, `\quad`, `\qquad`, or omit the spacing.
- No `\tag`: keep equation numbers outside the math (repo convention: a separate right-aligned `<p align="right">(x.y.z)</p>` plus an anchor).

## 2. Markdown eats backslashes before punctuation

GitHub's CommonMark pass runs before math extraction, so inside `$...$` any backslash followed by ASCII punctuation is removed:

| Written | GitHub feeds MathJax | Effect |
|---|---|---|
| `\,` | `,` | thin space becomes a comma |
| `\;` | `;` | thick space becomes a semicolon |
| `\:` | `:` | becomes a colon |
| `\!` | `!` | negative space becomes `!` |
| `\{` / `\}` | `{` / `}` | literal braces become grouping |
| `\%` | `%` | starts a TeX comment -> unclosed-brace errors |
| `\|` | `|` | double bar becomes single bar |
| `\_` | `_` | triggers `'_' allowed only in math mode` inside `\texttt{}` |

Fixes (preferred in this repo):
- Double the backslash when the punctuation form is needed: `\\,`, `\\;`, `\\:`, `\\!`, `\\%`, `\\$`, `\\#`, `\\&`, `\\_`, `\\{`, `\\}`, `\\|`, `\\*`. GitHub then feeds MathJax the intended `\,`, `\%`, `\{`, etc.
- Or use letter-named commands that Markdown does not touch: `\lbrace`, `\rbrace`, `\lvert`, `\rvert`, `\Vert`, `\ast`, `\quad`, `\qquad`, `\hspace{0.5em}`.
- Example: `\Big\{x\Big\}` -> `\Bigl\lbrace x \Bigr\rbrace` (or `\Bigl\\{ x \Bigr\\}`).
- Example: `\texttt{a_b}` -> `\texttt{a\\_b}`.
- Example: `50\%` -> `50\\%`.

## 3. Markdown emphasis and angle brackets

- Pairs of `*` inside math are eaten as Markdown emphasis, often destroying the math span or turning `^*` into `^_`. Never use literal `*` for a star superscript or multiply sign: use `\ast` (e.g. `\mathbf{w}^\ast`, `b^\ast`, `f^\ast(x)`).
- `<` or `>` immediately followed by a letter inside a braced group (`x_{<t}`, `x_{>t}`) fails MathJax (`Extra open brace or missing close brace`). Use `\lt` / `\gt`: `x_{\lt t}`, `x_{\gt t}`. (`a < b` with spaces is fine.)
- `#` in math mode errors (`You can't use 'macro parameter character #' in math mode`); use `\\#` or spell out text.

## 4. Delimiters

- `\Big{...\Big}` / `\big{...\big}` is invalid: `"{` is a grouping brace, not a delimiter. Use `\Bigl\lbrace ... \Bigr\rbrace` (or `\Bigl\\{ ... \Bigr\\}`).
- Match `\left`/`\right`, `\bigl`/`\bigr`, `\Bigl`/`\Bigr` correctly; `\Big|` is fine only when paired as a delimiter.
- Environments observed working: `aligned`, `smallmatrix`, `bmatrix`, `pmatrix`, `cases`.

## 5. GitHub page-wide math cap

GitHub's `math-renderer` counts `textContent.split("{").length` across all math elements in the same rendered file and refuses to render once the cumulative total exceeds **2000** (or a single expression has >1000 `{`). The error is the generic:

`Unable to render expression.`

This is **not** a LaTeX syntax error. Large chapters (thousands of `$...$` expressions) hit it and the tail of the page shows `Unable to render expression.` even though the LaTeX is valid. When diagnosing, re-render suspect elements with a fresh `data-run-id` to tell a cap failure from a real parse error.

### Splitting long files

A Markdown page that must display all its math on GitHub has to stay below the cap. Estimate a file's complexity outside code fences as

```python
sum(chunk.count("{") + 1 for chunk in math_chunks)   # keep <= ~1800 per file
```

Split any file whose estimated complexity exceeds ~1800 into separate files at `##` section boundaries, so each part stays comfortably below 2000 (leave headroom: the estimate above is approximate). Follow the chapter 24 naming style, e.g. `24_chapter_lm-01-pretrained.md`, or `NN_chapter_<slug>-01-<part>.md` / `-02-`, `-03-` for parts of an existing chapter; keep a chapter landing/TOC file linking the parts, and update cross-file links (`file.md#anchor`) to point at the part that now holds that anchor. Some large pages need **more than 2–3 parts**: measured complexity estimates are about 12.7k (32_mdl-optimization, ~8 parts), 11k (33_mdl-probability-statistics, ~7), 9.4k (30_mdl-linear-algebra, ~6), 9.2k (35_mdl-dynamics, ~6), 7.8k (34_mdl-information-theory, ~5), 6.1k (31_mdl-calculus, ~4), and 6.0k (23_diffusion-models, ~4); about a dozen more chapters (06–09, 15–18, 20–22) need ~2–3 parts each.

Prefer backticks for inline notation in new prose, as in sections 6.1–6.3, to keep pages under the cap.

## 6. Fast local preflight

Extract math expressions or grep for the known hazards before committing:

```bash
# Disallowed macros
grep -nE '\\(DeclareMathOperator|DeclarePairedDelimiters|renewtagform|newtagform|colorbox|fcolorbox|hphantom|vphantom|phantom|operatorname|Newextarrow|definecolor|mathchoice|unicode|mmlToken|tag)([^a-zA-Z]|$)' *.md

# Single-backslash punctuation inside math (check occurrences manually)
grep -nE '\\[\,;\:\!%\|{}_&#*$]' *.md

# Star superscripts and <... subscripts
grep -n '\^\*' *.md
grep -nE '_\{[<>]' *.md

# Invalid Big/big braces
grep -nE '\\[bB]ig\{' *.md
```

GitHub's own Markdown preprocessing can be tested without pushing:

```bash
curl -s -X POST https://api.github.com/markdown \
  -H 'Content-Type: application/json' \
  -d '{"text":"$x_{<t}$ and $50\\%$","mode":"gfm"}'
```

The returned `<math-renderer>` text shows exactly what MathJax will receive. Common MathJax error messages on GitHub:

- `The following macros are not allowed: ...` -> forbidden macro.
- `Missing open brace for superscript` -> `^*` mangled to `^_` by Markdown emphasis.
- `Extra open brace or missing close brace` -> `\lt`/`\gt` needed, `\%` eaten, or `\{`/`\}` stripped.
- `Missing or unrecognized delimiter for \Big` -> `\Big{` instead of `\Bigl\lbrace`.
- `'_' allowed only in math mode` -> unescaped `_` inside `\texttt{...}`.
- `You can't use 'macro parameter character #' in math mode` -> unescaped `#`.
- `Unable to render expression.` -> usually the page-wide cap; check whether the expression renders alone with a fresh `data-run-id`.
