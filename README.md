# resiliparse-mathcode

Keep maths and code when you extract web pages with [Resiliparse](https://github.com/chatnoir-eu/chatnoir-resiliparse).

Resiliparse's main-content extractor, which DCLM and Olmo 3 use, is fast and good at finding a page's article. But it was built to pull readable text, so it drops or garbles formulas and programs:

- **Maths:** MathJax, KaTeX and MathML come out as glyph soup (`n 2 12 n = 0`) or vanish, because the TeX source sits in a `<script>` or an annotation the extractor ignores.
- **Code:** indentation collapses, line-number gutters get mixed into the code, and short code blocks are dropped as "not content".

This file fixes that without changing Resiliparse. Before extraction, every formula and code block is swapped for a short placeholder, with its TeX or exact text kept aside. Resiliparse still decides where the content is. Afterwards the placeholders become `$inline$` / `$$display$$` LaTeX and fenced code blocks, and any formula or code block that main-content extraction dropped is put back next to the text around it.

It is a single file, an extract of locusparse, the parser behind the [Locus web datasets](https://huggingface.co/sunnysetia).

## Usage

```bash
pip install -r requirements.txt
```

```python
from resiliparse_mathcode import extract

text = extract(html)                      # main content, with maths and code kept
text = extract(html, main_content=False)  # the whole page
text = extract(html, cleanup=False)       # Resiliparse's own text, with only maths and code kept
```

```bash
python resiliparse_mathcode.py page.html
```

`cleanup=True` (the default) also applies a compact set of structural boilerplate rules from locusparse. It removes page chrome before extraction (nav, sidebars, page headers and footers, cookie notices, link lists). After extraction it takes out tag and category lists and a single-author article's byline, writes data tables as Markdown, and puts the page title back when extraction cut it.

## How much it keeps

These numbers come from 2,366 pages of Common Crawl's CC-MAIN-2024-51 that appear in Locus, Olmo 3 and FineWeb. The reference is our full parser's output on the same WARC records: 283 formulas and 1,087 indented code lines.

| | Formulas kept as LaTeX | Indented code lines kept exactly | Code pages that keep indentation |
|---|---|---|---|
| **resiliparse-mathcode** | **98%** | **100%** | **53 / 53** |
| Plain Resiliparse | 49% | 76% | 40 / 53 |
| Olmo 3 (Dolma 3) text | 48% | 41% | 39 / 53 |
| FineWeb text | 22% | 0% | 0 / 53 |

Prose is unaffected. With `cleanup=False`, 98% of plain Resiliparse's 5-word phrases are in the output. The lines that differ hold a formula where Resiliparse left a gap.

On pages with maths or code it is about 3.5× slower than plain Resiliparse. Pages without either are run through plain Resiliparse when `cleanup=False`.

## License

Apache-2.0, the same as Resiliparse.
