"""Keep maths and code when extracting web pages with Resiliparse.

Resiliparse's main-content extractor (used by DCLM and Olmo 3) is fast and good at finding a page's article, but it
was built to pull readable text, not formulas or programs. On the way it drops or garbles both:
  - maths: MathJax/KaTeX/MathML show up as glyph soup ("n 2 12 n = 0") or vanish, since the TeX source sits in a
    <script> or an annotation the extractor ignores;
  - code: indentation is collapsed, line-number gutters are mixed into the code, and short code blocks are dropped
    as "not content".

The fix here does not change Resiliparse. Before extraction, every formula and code block is taken out of the page
and replaced by a short opaque token (its TeX source or exact text kept aside). Resiliparse decides *where* the
content is, as it always does; the formulas and code never pass through it. Afterwards the tokens are swapped back as
$inline$ / $$display$$ LaTeX and ```fenced``` code, and a formula or code block that main-content extraction
dropped is put back next to the text around it.

This is an extract of locusparse, our full parser, in two parts:
  - the maths and code handling above (always on);
  - cleanup (cleanup=True, the default): a compact subset of locusparse's boilerplate rules, all structural (tags,
    ARIA roles, common class/id words, link density): page chrome (nav, sidebars, page headers and footers, cookie
    notices, share boxes, link lists) removed before extraction, data tables written as Markdown, a post's tag and
    category lists and a single-author article's byline taken out of the text afterwards, and the page's title put
    back when extraction cut it.
    cleanup=False gives Resiliparse's own text with only the maths and code kept.
It leaves out locusparse's many finer rules (dates, hidden content, mail archives, site quirks).

Usage:
    from resiliparse_mathcode import extract
    text = extract(html_bytes_or_str)                 # main content, with maths and code kept
    text = extract(html, main_content=False)          # the whole page
    text = extract(html, cleanup=False)               # Resiliparse's own text, with only maths and code kept

    python resiliparse_mathcode.py page.html

Requires: resiliparse, lxml. License: Apache-2.0 (as Resiliparse).
"""
import re
import sys
from urllib.parse import parse_qs, unquote, urlparse

import lxml.html
from lxml import etree
from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import bytes_to_str, detect_encoding
from resiliparse.parse.html import HTMLTree

TOKEN = re.compile(r"XQZ([MDCT])(\d{5})XQZ")     # M inline maths, D display maths, C code, T table
OPTS = dict(preserve_formatting=True, list_bullets=True, alt_texts=False, links=False, form_fields=False,
            noscript=False)


# ---------------------------------------------------------------- tokens

class Store:
    def __init__(self):
        self.items = []

    def add(self, kind, text, lang=""):
        self.items.append((kind, text, lang))
        return f"XQZ{kind}{len(self.items) - 1:05d}XQZ"


def replace(el, token, block):
    """Swap el for its token: a paragraph of its own for a block, a word inside the text for inline maths."""
    parent = el.getparent()
    if parent is None:
        return
    new = etree.Element("p" if block and parent.tag not in ("p", "span", "a", "li", "td", "th", "em", "b") else "span")
    new.text = token if block else f" {token} "
    new.tail = el.tail
    parent.replace(el, new)


def drop(el):
    """Remove el but keep the text after it."""
    parent, prev = el.getparent(), el.getprevious()
    if parent is None:
        return
    if el.tail:
        if prev is not None:
            prev.tail = (prev.tail or "") + el.tail
        else:
            parent.text = (parent.text or "") + el.tail
    parent.remove(el)


def attached(el, root):
    return el is root or any(a is root for a in el.iterancestors())


# ---------------------------------------------------------------- maths

GREEK = dict(zip("αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ",
                 r"alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon "
                 r"phi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Phi Psi Omega".split()))
SYMBOLS = {**{k: "\\" + v for k, v in GREEK.items()},
           "∑": r"\sum", "∏": r"\prod", "∫": r"\int", "∂": r"\partial", "∇": r"\nabla", "∞": r"\infty", "±": r"\pm",
           "×": r"\times", "÷": r"\div", "·": r"\cdot", "⋅": r"\cdot", "≤": r"\leq", "≥": r"\geq", "≠": r"\neq",
           "≈": r"\approx", "≡": r"\equiv", "→": r"\to", "⇒": r"\Rightarrow", "⇔": r"\Leftrightarrow", "∈": r"\in",
           "∉": r"\notin", "⊂": r"\subset", "⊆": r"\subseteq", "∪": r"\cup", "∩": r"\cap", "∅": r"\emptyset",
           "∀": r"\forall", "∃": r"\exists", "…": r"\ldots", "⋯": r"\cdots", "ℝ": r"\mathbb{R}", "ℕ": r"\mathbb{N}",
           "ℤ": r"\mathbb{Z}", "ℚ": r"\mathbb{Q}", "ℂ": r"\mathbb{C}", "ℏ": r"\hbar", "−": "-", "′": "'",
           "\u2061": "", "\u2062": "", "\u2063": "", "{": r"\{", "}": r"\}"}
FUNCS = {"sin", "cos", "tan", "log", "ln", "exp", "lim", "max", "min", "sup", "inf", "det", "gcd", "sinh", "cosh"}


def local(el):
    return el.tag.rsplit("}", 1)[-1].lower() if isinstance(el.tag, str) else ""


def mathml(el):
    """Presentation MathML to LaTeX, for <math> with no TeX source. Covers the common elements; others give their
    children's LaTeX."""
    t, ch, s = local(el), [c for c in el if isinstance(c.tag, str)], (el.text or "").strip()
    g = lambda x: (lambda v: v if len(v) == 1 else "{" + v + "}")(mathml(x))
    if t in ("mi", "mn", "mo"):
        if s in FUNCS:
            return "\\" + s
        return r"\mathrm{" + s + "}" if t == "mi" and len(s) > 1 and s.isalpha() else "".join(SYMBOLS.get(c, c) for c in s)
    if t == "mtext":
        return r"\text{" + s + "}" if s else ""
    if t in ("annotation", "annotation-xml"):
        return ""
    if t == "msup" and len(ch) == 2:
        return g(ch[0]) + "^" + g(ch[1])
    if t == "msub" and len(ch) == 2:
        return g(ch[0]) + "_" + g(ch[1])
    if t in ("msubsup", "munderover") and len(ch) == 3:
        return g(ch[0]) + "_" + g(ch[1]) + "^" + g(ch[2])
    if t in ("munder", "mover") and len(ch) == 2:
        return g(ch[0]) + ("_" if t == "munder" else "^") + g(ch[1])
    if t == "mfrac" and len(ch) == 2:
        return r"\frac{" + mathml(ch[0]) + "}{" + mathml(ch[1]) + "}"
    if t == "msqrt":
        return r"\sqrt{" + " ".join(map(mathml, ch)) + "}"
    if t == "mroot" and len(ch) == 2:
        return r"\sqrt[" + mathml(ch[1]) + "]{" + mathml(ch[0]) + "}"
    if t == "mtable":
        rows = [" & ".join(mathml(td) for td in tr if isinstance(td.tag, str)) for tr in ch]
        return r"\begin{matrix} " + r" \\ ".join(rows) + r" \end{matrix}"
    return " ".join(x for x in map(mathml, ch) if x) if ch else "".join(SYMBOLS.get(c, c) for c in s)


def clean_tex(s):
    s = (s or "").strip()
    m = re.fullmatch(r"\{\s*\\(?:display|text)style\s*(.*)\}", s, re.S)
    if m:
        s = m.group(1).strip()
    for a, b in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")):
        if s.startswith(a) and s.endswith(b) and len(s) > len(a) + len(b):
            return s[len(a):-len(b)].strip()
    return s


def math_source(m):
    """TeX for a <math> element: its TeX annotation, alttext, data-original, else converted MathML."""
    ann = m.xpath(".//*[local-name()='annotation'][@encoding='application/x-tex' or @encoding='TeX']")
    if ann and (ann[0].text or "").strip():
        return ann[0].text
    try:
        return m.get("alttext") or m.get("data-original") or m.get("data-tex") or " ".join(mathml(m).split())
    except RecursionError:
        return ""


MATH_IMG = re.compile(r"latex|mathtex|codecogs|/tex\?|wp-latex|mimetex|cht=tx|math/render", re.I)
MATH_IMG_CLASS = re.compile(r"\b(latex|tex|math|mwe-math|equation|formula|displayformula|inlineformula)\b", re.I)
MJ_RENDERED = re.compile(r"\bMathJax(_Preview|_Display|_SVG|_SVG_Display|_CHTML)?\b|\bMJXc-|\bMJX_Assistive_MathML\b")
DISPLAY_CLASS = re.compile(r"katex-display|mathjax_display|math-display|displaymath|mwe-math-mathml-display|ltx_equation")


def is_display(el):
    for a in el.iterancestors():
        if DISPLAY_CLASS.search(a.get("class") or ""):
            return True
        if a.tag in ("p", "li", "td", "body"):
            return False
    return False


def math_pass(root, store):
    put = lambda el, tex, disp: tex.strip() and replace(el, store.add("D" if disp else "M", clean_tex(tex)), disp)
    # MathJax 2 source: <script type="math/tex; mode=display">
    for s in root.xpath("//script[starts-with(@type,'math/')]"):
        typ = s.get("type").lower()
        tex = s.text or ""
        if typ == "math/mml":
            try:
                tex = math_source(etree.fromstring(tex))
            except Exception:
                tex = ""
        put(s, tex, "mode=display" in typ) if tex.strip() else drop(s)
    # KaTeX: the TeX is in the hidden MathML's annotation; the rendered HTML beside it goes with the wrapper
    for k in root.xpath("//*[contains(concat(' ',normalize-space(@class),' '),' katex ')]"):
        if not attached(k, root):
            continue
        ms = k.xpath(".//*[local-name()='math']")
        par = k.getparent()
        disp = par is not None and "katex-display" in (par.get("class") or "")
        if ms:
            put(par if disp else k, math_source(ms[0]), disp)
    # MathJax 3 containers, Wikipedia's math spans, then any <math> left
    for c in root.xpath("//mjx-container|//*[contains(@class,'mwe-math-element')]"):
        if not attached(c, root):
            continue
        ms = c.xpath(".//*[local-name()='math']")
        img = c.xpath(".//img[@alt]")
        tex = math_source(ms[0]) if ms else (c.get("data-latex") or (img[0].get("alt") if img else ""))
        disp = c.get("display") in ("true", "block") or "display" in (c.get("class") or "") or \
            bool(ms and ms[0].get("display") == "block")
        put(c, tex, disp) if tex.strip() else drop(c)
    for m in root.xpath("//*[local-name()='math']"):
        if attached(m, root) and m.getparent() is not None:
            tex = math_source(m)
            disp = m.get("display") == "block" or is_display(m)
            put(m, tex, disp) if tex.strip() else drop(m)
    # TeX written for client-side KaTeX (WordPress plugins, data-expr) and LaTeX images (alt text or the URL's query)
    for el in root.xpath("//*[@data-expr] | //*[contains(@class,'katex-eq') or contains(@class,'ql-formula')]"):
        if attached(el, root):
            put(el, el.get("data-expr") or el.text_content(), el.get("data-katex-display") == "true")
    for img in root.iter("img"):
        src, cls, alt = img.get("src") or img.get("data-src") or "", img.get("class") or "", (img.get("alt") or "").strip()
        if not (MATH_IMG.search(src) or MATH_IMG_CLASS.search(cls)) or img.getparent() is None:
            continue
        q = parse_qs(urlparse(src).query)
        tex = alt if alt and not re.fullmatch(r"(?i)latex|tex|math|equation|formula|image|[\w-]*\.(png|gif|svg)", alt) \
            else next((q[k][0] for k in ("latex", "chl", "tex", "eq") if q.get(k)), "") or \
            (unquote(urlparse(src).query).replace("&space;", " ") if re.search(r"codecogs|mimetex|mathtex", src) else "")
        if tex:
            put(img, tex, "display" in cls)
    # rendered copies MathJax 2 left beside its source (CHTML, SVG, previews): the source is already a token
    for el in root.iter():
        if isinstance(el.tag, str) and MJ_RENDERED.search(el.get("class") or "") and attached(el, root):
            drop(el)


# ---------------------------------------------------------------- code

GUTTER = re.compile(r"(^|[\s_-])(gutter|line-?numbers?(-rows)?|linenos?|lineno|hljs-ln-n(umbers)?|blob-num|"
                    r"rouge-gutter|code-line-number|linenodiv)($|[\s_-])", re.I)
CHROME = re.compile(r"\b(copy|clipboard|btn|button|toolbar|code-header|lang-label|copy-code)\b", re.I)
HIGHLIGHTER = re.compile(r"\b(syntaxhighlighter|codehilite|hljs|CodeMirror|cm-content|prettyprint|geshi|w3-code|"
                         r"sourceCode|programlisting)\b", re.I)
LANG = re.compile(r"(?:^|\s)(?:language-|lang-|highlight-source-|highlight-|brush:\s*)([a-z0-9+#_.-]+)", re.I)
BLOCKS = {"div", "p", "li", "tr", "table", "tbody", "ol", "ul", "section", "h1", "h2", "h3", "h4", "h5", "h6"}


def code_text(el, collapse=False):
    """The code's exact text: line numbers and copy buttons out, <br> and block children as line breaks. collapse
    reads whitespace as a browser does, for code laid out with <br> and &nbsp; outside a <pre>."""
    buf = []

    def walk(e):
        tag = e.tag.lower() if isinstance(e.tag, str) else ""
        skip = not tag or tag in ("script", "style", "button") or GUTTER.search(e.get("class") or "") or \
            (tag in ("div", "span") and CHROME.search(e.get("class") or ""))
        if not skip:
            if tag == "br":
                buf.append("\n")
            if tag in BLOCKS and buf and not buf[-1].endswith("\n"):
                buf.append("\n")
            buf.append(e.text or "")
            for c in e:
                walk(c)
            if tag in BLOCKS:
                buf.append("\n")
        if e is not el:
            buf.append(e.tail or "")

    walk(el)
    s = "".join(buf).replace("\r\n", "\n")
    if collapse:
        s = "\n".join(re.sub(r"[ \t\r\n]+", " ", l).strip(" ") for l in s.replace("\n", "\x00").split("\x00"))
    lines = [l.replace("\xa0", " ").rstrip() for l in s.split("\n")]
    return "\n".join(lines).strip("\n")


def lang_of(el):
    for e in [el] + el.xpath(".//code")[:1] + list(el.iterancestors())[:3]:
        v = e.get("data-lang") or e.get("data-language")
        m = LANG.search(e.get("class") or "")
        if v or m:
            v = (v or m.group(1)).lower()
            return "" if v in ("plaintext", "plain", "text", "none", "nohighlight") else v
    return ""


def code_pass(root, store):
    for pre in list(root.iter("pre")):
        if pre.getparent() is None or not attached(pre, root) or any(a.tag == "pre" for a in pre.iterancestors()):
            continue
        # a highlighter's table: a gutter cell of line numbers beside the code cell; the whole table is the block
        unit, table = pre, next((a for a in pre.iterancestors() if a.tag == "table"), None)
        if table is not None and (table.xpath(".//*[contains(@class,'lineno') or contains(@class,'gutter') or "
                                              "contains(@class,'line-number')]") or HIGHLIGHTER.search(table.get("class") or "")):
            unit = table
            cells = [td for td in table.xpath(".//td[.//pre]") if not GUTTER.search(td.get("class") or "")
                     and not re.fullmatch(r"[\d\s]*", td.text_content())]
            text = "\n".join(code_text(td) for td in cells)
        else:
            text = code_text(pre)
        if text.strip():
            replace(unit, store.add("C", text, lang_of(pre)), True)
    # highlighters that lay code out without <pre> (CodeMirror, SyntaxHighlighter rows, hljs divs): outermost only
    for el in list(root.iter("div", "td", "ol", "code", "table")):
        if el.getparent() is None or not attached(el, root) or not HIGHLIGHTER.search(el.get("class") or ""):
            continue
        if any(HIGHLIGHTER.search(a.get("class") or "") for a in el.iterancestors()):
            continue
        if el.xpath(".//br") or len(el.xpath(".//*[contains(@class,'line')]")) >= 2:
            text = code_text(el, collapse=bool(el.xpath(".//br")))
            if text.strip():
                replace(el, store.add("C", text, lang_of(el)), True)
    # a <code> with line breaks outside any <pre>, then inline code as `backticks`
    for c in list(root.iter("code")):
        if c.getparent() is not None and attached(c, root) and (c.xpath(".//br") or c.text_content().strip().count("\n") >= 2):
            text = code_text(c, collapse=bool(c.xpath(".//br")))
            if text.strip():
                replace(c, store.add("C", text, lang_of(c)), True)
    for c in list(root.xpath("//code|//kbd|//samp")):
        t = " ".join(c.text_content().split())
        if c.getparent() is not None and t and "XQZ" not in t:
            span = etree.Element("span")
            span.text, span.tail = f"`{t}`", c.tail
            c.getparent().replace(c, span)


# ---------------------------------------------------------------- cleanup (optional, cleanup=True)
# A compact subset of locusparse's boilerplate rules, each structural (tags, ARIA roles, common class/id words, link
# density), none for a particular site. They run on the tree before extraction, as in locusparse, except tag and
# category lists: those are noted and their text taken out afterwards, since removing them first changed
# Resiliparse's main-content choice on some pages.

_COOKIE_CLS = (r"cookies?(?:banner|notice|consent|law|bar|popup|box|alert|message|modal|wrapper|container|ck|policy|"
               r"warning|hinweis|layer|overlay|dialog|panel|info)|cmplz|onetrust|cookiebot|cybotcookiebot|didomi|"
               r"iubenda|usercentrics|cookieyes|cky-consent|borlabs-cookie")
CHROME_RX = re.compile(
    r"(^|[\s_-])(nav|navbar|navigation|navbox|menu|menubar|breadcrumbs?|sidebar|side-bar|sidenav|footer|cookie|"
    r"consent|gdpr|share|sharing|social|subscribe|newsletter|advert|advertisement|ads|ad-container|banner|toolbar|"
    r"pagination|pager|skip-link|skiplink|masthead|site-header|topbar|top-bar|toc|table-of-contents|related-posts|"
    r"related-articles|popular-posts|widget-area|widgets-area|sidebar-widget|catlinks|printfooter|mw-jump|vector-menu|"
    r"mw-portlet|navbar-collapse|offcanvas|drawer|modal|popup|login|signup|dropdown|dropdown-menu|"
    r"version-?select(?:or)?|versions|lang(?:uage)?-?(?:select|switch|picker|menu)|video-?player|player-?hints?|"
    r"back-?to-?top|skip-?to-?content|visually-hidden|sr-only|screen-reader-text|" + _COOKIE_CLS + r")($|[\s_-])", re.I)
# chrome words that mark junk even around long text (cookie policies, newsletter pitches and ad blocks run long)
STRONG_RX = re.compile(
    r"(^|[\s_-])(cookie|consent|gdpr|modal|popup|newsletter|subscribe|signup|login|advert|advertisement|ads|"
    r"ad-container|banner|share|sharing|social|related-posts|related-articles|popular-posts|offcanvas|drawer|dropdown|"
    + _COOKIE_CLS + r")($|[\s_-])", re.I)
CHROME_ROLES = {"navigation", "banner", "contentinfo", "complementary", "search", "menu", "menubar", "dialog"}
COOKIE_TEXT = re.compile(r"\bcookies?\b|\bcookie-", re.I)
CONSENT_TEXT = re.compile(r"\b(accept\w*|agree\w*|consent\w*|allow all|decline|reject\w*|refuse|got it|akzept\w*|"
                          r"zustimm\w*|accepter|aceptar|accett\w*|accepteren|aceitar)\b", re.I)
INLINE_CHROME = re.compile(r"\b(mw-editsection|editsection|edit-link|anchor-link|headerlink|permalink|heading-anchor|"
                           r"hash-link)\b")
ACCORDION = re.compile(r"accordion|faq", re.I)
NOT_PANEL = re.compile(r"nav|menu|filter|sidebar|teaser|modal|popup|login|cart|account|search|toolbar", re.I)
SCRAP_EXEMPT = re.compile(r"answer|comment|post-?text|review|reference|citation|cite|footnote|bibliograph", re.I)
WORDS = re.compile(r"\w+")
TEXT_ENTRY = {"text", "email", "tel", "password", "search", "url"}


def cid(el):
    """class + id, with BEM modifiers ("--sidebar") taken off: they describe the layout around the block."""
    return re.sub(r"--[\w-]*", "", (el.get("class") or "") + " " + (el.get("id") or ""))


def flat(el):
    return " ".join(" ".join(t for t in el.xpath(".//text()[not(ancestor::script or ancestor::style)]")).split()) \
        if isinstance(el.tag, str) else ""


def stats(body):
    """element -> (text length, link-text length, holds a maths/code token), in one bottom-up pass. Script, style
    and template text doesn't count (a Next.js page carries its whole data as JSON in a <script>)."""
    st = {}
    for el in reversed([e for e in body.iter() if isinstance(e.tag, str)]):
        if el.tag in ("script", "style", "noscript", "template", "svg"):
            st[el] = (0, 0, False)
            continue
        t, l, tok = len(" ".join((el.text or "").split())), 0, "XQZ" in (el.text or "")
        for c in el:
            if isinstance(c.tag, str):
                ct, cl, ctok = st[c]
                t, l, tok = t + ct, l + cl, tok or ctok
            t += len(" ".join((c.tail or "").split()))
            tok = tok or "XQZ" in (c.tail or "")
        is_link = el.tag == "a" and not (el.get("href") or "").startswith("#")
        st[el] = (t, t if is_link else l, tok)
    return st


def prose_rich(el):
    """Two real paragraphs (25+ words, ending a sentence, few links) and 400+ characters of them."""
    n = chars = 0
    for p in el.iter("p", "div", "li", "blockquote", "td"):
        if p.tag != "p" and any(isinstance(c.tag, str) and c.tag in BLOCKS for c in p.iterdescendants()):
            continue
        t = flat(p)
        if len(t.split()) >= 25 and re.search(r"[.!?…:)\"”’。！？]$", t) and \
                sum(len(a.text_content() or "") for a in p.iter("a")) <= 0.2 * len(t):
            n, chars = n + 1, chars + len(t)
    return n >= 2 and chars >= 400


def in_accordion(el):
    if NOT_PANEL.search(cid(el)):
        return False
    return any(a.tag not in ("body", "html") and any(ACCORDION.search(t) and not NOT_PANEL.search(t)
                                                      for t in cid(a).split()) for a in [el] + list(el.iterancestors())[:2])


def data_table(t):
    """A caption or a header row of 2+ <th>, over 3+ rows of 2+ cells: data, however many cells are links."""
    rows = [[c for c in r if isinstance(c.tag, str) and c.tag in ("td", "th")] for r in t.iter("tr")]
    header = bool(rows) and len(rows[0]) >= 2 and all(c.tag == "th" for c in rows[0])
    return (header or t.find("caption") is not None) and sum(1 for r in rows[1 if header else 0:] if len(r) >= 2) >= 3


def link_scraps(el):
    """4+ links and no phrase (6+ words) or code outside them: a menu with counts, a listing's dates."""
    if el.tag == "table" or el.find(".//table") is not None or el.find(".//dl") is not None or \
            any(SCRAP_EXEMPT.search(cid(a)) for a in [el] + list(el.iterancestors())):
        return False
    links = 0
    for x in el.iter():
        if not isinstance(x.tag, str):
            continue
        in_a = x.tag == "a" or any(a.tag == "a" for a in x.iterancestors())
        links += x.tag == "a"
        tail_out = x is not el and not any(a.tag == "a" for a in x.iterancestors())
        for t in ((x.text if not in_a else ""), (x.tail if tail_out else "")):
            if t and (len(WORDS.findall(t)) >= 6 or re.search(r"::|->|=>|[{};]", t)):
                return False
    return links >= 4


def prune(root):
    """Remove page chrome before extraction: <nav>, <aside>, page-level <header>/<footer>, ARIA chrome roles, forms,
    blocks named like chrome (menu, sidebar, cookie, share...), cookie notices, skip links, link-dense blocks, and
    headings left alone by them. Never a block with maths or code, <main>/<article> or what holds it, or one with
    over 35% of the page's text (unless it is a page frame: <footer>, <nav>, <aside> outside the article)."""
    body = root.find(".//body")
    body = root if body is None else body
    st = stats(body)
    total = max(st[body][0] - st[body][1], 1)
    main_like = set(root.xpath("//main|//article|//*[@role='main']"))
    holds_main = set()
    for m in root.xpath("//main|//*[@role='main']") + [a for a in body.iter("article") if st[a][0] - st[a][1] >= .5 * total]:
        holds_main.add(m)
        holds_main.update(m.iterancestors())
    big = lambda el: st.get(el, (0, 0, 0))[0] - st.get(el, (0, 0, 0))[1] > .35 * total
    touched = set()

    def cut(el):
        touched.add(el.getparent())
        drop(el)

    for el in list(st):
        if el is body or el.getparent() is None or st[el][2] or el in main_like or el in holds_main or \
                not attached(el, root):
            continue
        in_article = any(a.tag in ("article", "main") for a in el.iterancestors())
        builder = el.get("data-elementor-type")   # Elementor draws a site header/footer/popup as a <div>
        frame = (el.tag in ("footer", "nav", "aside") or builder in ("footer", "popup") or
                 el.get("role") in ("contentinfo", "navigation", "complementary")) \
            and not in_article and el.find(".//h1") is None and not prose_rich(el)
        if el.tag in ("nav", "aside") or el.get("role") in CHROME_ROLES:
            chrome = True
        elif el.tag in ("header", "footer") or builder in ("header", "footer", "popup"):
            chrome = not in_article   # an article's own header holds its title and byline
        elif el.tag in ("div", "section", "ul", "ol", "table", "span", "td", "form") and CHROME_RX.search(cid(el)):
            chrome = (bool(STRONG_RX.search(cid(el))) or not prose_rich(el)) and not in_accordion(el)
        elif el.tag == "form":
            chrome = (any(i.tag == "textarea" or (i.get("type") or "text").lower() in TEXT_ENTRY
                          for i in el.iter("input", "textarea")) or not prose_rich(el)) and el.find(".//article") is None
        else:
            continue
        if chrome and (not big(el) or frame):
            cut(el)
    # cookie notices found by their text (utility classes no chrome word matches), skip links, [edit] links
    for el in list(body.iter("div", "section", "dialog", "form")):
        if el.getparent() is None or el in main_like or el in holds_main or not attached(el, root):
            continue
        t = flat(el)
        if 30 <= len(t) <= 1500 and "XQZ" not in t and COOKIE_TEXT.search(t[:300]) and CONSENT_TEXT.search(t) and \
                el.find(".//h1") is None and not prose_rich(el) and not any(a in main_like for a in el.iterancestors()):
            cut(el)
    for a in list(body.iter("a")):
        if a.getparent() is not None and re.match(r"^(skip|jump) to\b", flat(a).lower()) and len(flat(a)) < 40:
            drop(a)
    for el in list(body.iter("span", "a", "div")):
        if el.getparent() is not None and INLINE_CHROME.search(el.get("class") or ""):
            drop(el)
    # link-dense blocks: lists, tables and divs mostly made of links (stats again, without the chrome just removed)
    st = stats(body)
    for el in list(body.iter("ul", "ol", "table", "div")):
        if el.getparent() is None or el in holds_main or not attached(el, root):
            continue
        tl, ll, tok = st.get(el, (0, 0, True))
        if tok or tl < 25 or (el.tag == "table" and data_table(el)):
            continue
        if not (ll / tl > .65 or (ll / tl > .4 and link_scraps(el))) or big(el):
            continue
        near = next((a for a in el.iterancestors() if a.tag in ("div", "section", "article", "td", "main",
                                                                "blockquote", "body")), None)
        if near is not None and near.tag != "body" and st[near][0] - st[near][1] >= max(3 * tl, 300):
            continue  # a reference list at the end of an answer: inside prose, not a menu region
        if el.tag != "table" and any(data_table(t) for t in el.iter("table")):
            continue
        cut(el)
    # a heading that is now the only text of a block something was removed from (its menu went)
    for h in list(body.iter("h2", "h3", "h4", "h5", "h6")):
        p = h.getparent()
        if p is not None and p in touched and p.tag in ("div", "section", "nav", "li", "span") and flat(h) and flat(p) == flat(h):
            drop(h)


def cell_text(td):
    out = []
    for node in td.iter():
        if isinstance(node.tag, str) and node is not td and node.tag in BLOCKS | {"br"}:
            out.append(" ")
        out.append(node.text or "" if isinstance(node.tag, str) else "")
        if node is not td:
            out.append(node.tail or "")
    return " ".join("".join(out).split()).replace("|", "\\|")


def table_pass(root, store):
    """Tables of text (no block structure inside: a table holding paragraphs or lists is layout) become Markdown."""
    for t in sorted(root.iter("table"), key=lambda e: -len(list(e.iterancestors()))):
        if t.getparent() is None or not attached(t, root) or "XQZ" in t.text_content() or \
                t.xpath(".//table|.//p|.//div//div|.//ul|.//ol|.//h1|.//h2|.//h3"):
            continue
        tl = len(flat(t))
        if not tl or sum(len(flat(a)) for a in t.iter("a")) > .5 * tl:
            continue
        rows = [[cell_text(c) for c in tr if isinstance(c.tag, str) and c.tag in ("td", "th")] for tr in t.iter("tr")]
        rows = [r for r in rows if any(r)]
        if len(rows) < 2:
            continue
        w = max(map(len, rows))
        rows = [r + [""] * (w - len(r)) for r in rows]
        keep = [j for j in range(w) if any(r[j] for r in rows)]
        rows = [[r[j] for j in keep] for r in rows]
        if len(keep) < 2:
            continue
        md = "\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(keep)] +
                       ["| " + " | ".join(r) + " |" for r in rows[1:]])
        replace(t, store.add("T", md), True)


# A post's tags and categories ("Tags: python, async", "Posted in News"): every link in the block goes to a tag or
# category page (rel="tag" / "category", or a /tag/, /category/... path with a short name), and the block's own text
# is at most a 3-word label with no digits (a shop's "SKU: X1402 Category: Gowns" keeps its SKU).
TAXO_HREF = re.compile(r"/(?:tags?|tagged|category|categories|search/label)/[^/?#\s]", re.I)
TAXO_EDGE = " \t•*·|,–—/-"


def taxo_link(a):
    rel = (a.get("rel") or "").lower().split()
    return "tag" in rel or "category" in rel or \
        (TAXO_HREF.search(a.get("href") or "") is not None and len(WORDS.findall(a.text_content() or "")) <= 4)


def taxo_runs(el):
    """The block's text as (text, is_link) runs."""
    runs = []

    def walk(node, in_a):
        if not isinstance(node.tag, str):
            return
        a = in_a or node.tag == "a"
        runs.append((" ".join((node.text or "").split()), a))
        for c in node:
            walk(c, a)
            runs.append((" ".join((c.tail or "").split()), a))
    walk(el, False)
    return [r for r in runs if r[0]]


def taxo_rx(texts, glued=False):
    # separators alone (", ", " | ") are optional: Resiliparse or a line's end can lose them
    body = r"\s*".join((lambda b: b if re.search(r"\w", t) else f"(?:{b})?")(r"\s*".join(map(re.escape, t.split())))
                       for t in texts)
    return re.compile(("" if glued else r"(?:^|(?<=\W))") + body + r"(?=\W|$)") if body else None


def note_taxonomy(root):
    """The page's tag and category blocks, as (whole text, label alone, has a label) patterns."""
    found, seen = [], set()
    for el in root.iter("div", "span", "p", "ul", "ol", "li", "section", "footer", "header", "small", "dl", "dd"):
        if any(a in seen for a in el.iterancestors()):
            continue
        links = [a for a in el.iter("a") if not (a.get("href") or "").startswith("#")]
        if not links or not all(map(taxo_link, links)) or el.find(".//h1") is not None or \
                el.find(".//img") is not None or "XQZ" in el.text_content():
            continue
        own = re.sub(r"\(\s*\d[\d,.]*\s*\)", " ", " ".join(t for t, link in taxo_runs(el) if not link))
        # a label: 3 words, 24 letters, 6 CJK characters, no digits ("SKU: GL1402H Category:" keeps its SKU, and
        # "ルーチェサーチ株式会社 / <a>北溟産業株式会社</a>" is a maker field's value, not a label)
        if re.search(r"\d", own) or len(WORDS.findall(own)) > 3 or sum(c.isalpha() for c in own) > 24 or \
                len(re.findall("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", own)) > 6:
            continue
        seen.add(el)
        runs = taxo_runs(el)
        full = taxo_rx([t for t, _ in runs])
        bare = taxo_rx([t for t, link in runs if not link], glued=True) if re.search(r"\w{4,}", own) else None
        if full is not None:
            found.append((full, bare, bool(WORDS.search(own))))
    return found


def unmark_taxonomy(text, found):
    """Each noted block out of the text, once, only from a short line (at most 8 other words), never from code or a
    formula. A block of links alone must be the whole line; a label left alone may end a line ("... Tagged ,")."""
    lines = text.split("\n")
    for full, bare, label in found:
        for i, line in enumerate(lines):
            if line is None or "XQZ" in line:
                continue
            if not label:
                if full.fullmatch(line.strip(TAXO_EDGE)):
                    lines[i] = None
                    break
                continue
            m = full.search(line)
            if not m and bare is not None:
                m = next((b for b in bare.finditer(line) if not line[b.end():].strip(TAXO_EDGE) and (
                    b.start() == 0 or not line[b.start() - 1].isalnum() or
                    (line[b.start()].isupper() and line[b.start() - 1].islower()))), None)
            if not m:
                continue
            rest = line[:m.start()] + line[m.end():]
            if len(WORDS.findall(rest)) > 8:
                continue
            rest = re.sub(r"([|·•/–—-])(?:[ \t]*[|·•/–—-])+", r"\1", rest)   # "/in News /by Jane" -> "by Jane"
            indent = rest[:len(rest) - len(rest.lstrip())]
            rest = indent + rest.strip().strip("|·•,–—/- \t")
            lines[i] = rest if re.search(r"\w", rest) else None
            break
    return "\n".join(l for l in lines if l is not None)


# An article's byline ("By Jane Smith", "Posted by admin") is page furniture, like its date; on a page with posts by
# two or more people (a thread, comments with names) every name stays, since there it says who said what. The byline
# is the element a theme names for it, with one short name, outside comments, replies and author boxes. The tree is
# left alone; the line is dropped after extraction when it holds only the name, its "By" and at most a label.
BYLINE_CLASS = re.compile(r"(?:^|[\s_-])(?:byline|by-line|author|post-author|entry-author|author-name|meta-author|"
                          r"article-author|wp-block-post-author)(?:$|[\s_-])", re.I)
BYLINE_SKIP = re.compile(r"comment|reply|replies|review|answer|crawler|message|thread|topic|forum|postbit|quote|"
                         r"authors|contrib|bio|box|profile|card", re.I)
BY_LEAD = r"(?:(?:written|posted|published|story|words|text|reported)\s+by|by|par|von|por|door|da|di|autor:?|" \
          r"auteur\s*:?|author\s*:?)"
MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|" \
        r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DATE_LABEL = re.compile(r"(?i)^[\W_]*(?:(?:posted|published|updated|last updated|modified|created|date|dated|on|at)"
                        r"[\W_]*)*$")


def note_bylines(root):
    names = set()
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        if not (el.get("rel") == "author" or (el.get("itemprop") or "").lower() == "author" or
                BYLINE_CLASS.search((el.get("class") or "") + " " + (el.get("id") or ""))):
            continue
        name = re.sub(r"(?i)^\W*" + BY_LEAD + r"(?:\s+|$)", "", " ".join(el.text_content().split()))
        # a dated byline: the name ends at "on", a separator, "June 3" or a digit
        name = re.split(r"(?i)\s+(?:on|at)\s+|\s+[|·•–—/-]\s+|\d|\b" + MONTH + r"\.?\s*\d", name)[0].strip(" :|·•,-")
        if not name or len(name) > 60 or len(name.split()) > 4 or re.search(r"[,;]|XQZ", name) or \
                re.fullmatch(r"(?i)" + BY_LEAD + r"|admin|author|posted|written", name):
            continue
        if any(a.tag in ("table", "dl", "nav", "aside", "li") or
               BYLINE_SKIP.search((a.get("class") or "") + " " + (a.get("id") or "") + " " + (a.get("itemprop") or ""))
               for a in el.iterancestors() if a.tag not in ("html", "body")):
            continue
        names.add(name)
    if len({n.lower() for n in names}) != 1:   # none, or a page with two or more authors: keep every name
        return None
    body = r"\s+".join(re.escape(w) for w in names.pop().split())
    return re.compile(r"(?:^|(?<=\W))(?:(?i:" + BY_LEAD + r")\s*)?" + body + r"(?=\W|$|(?<=[a-z])[A-Z])")


def unmark_bylines(text, rx):
    lines, fence, gone = text.split("\n"), False, []
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            fence = not fence
        m = None if fence or "XQZ" in line else rx.search(line)
        if m:
            rest = " ".join((line[:m.start()] + " " + line[m.end():]).split()).strip("|·•,–—/-: \t")
            if not re.search(r"\w", rest) or DATE_LABEL.match(rest):
                lines[i] = None
                gone.append(i)
    for i in gone:   # "Posted" or "Posted on" left on its own line beside the name
        for j in (i - 1, i + 1, i - 2, i + 2):
            if 0 <= j < len(lines) and lines[j] is not None and re.search(r"\w", lines[j]) and \
                    DATE_LABEL.match(lines[j].strip()):
                lines[j] = None
    return "\n".join(l for l in lines if l is not None)


H1_SKIP = re.compile(r"\b(logo|brand|site-?title|site-?name|masthead|sr-only|visually-hidden|screen-reader)\b", re.I)


def page_h1(root):
    """The page's main heading: the first <h1> outside the site's header, nav and footer (a post's own title
    header, an unlinked h1 with no menu, counts as the post's)."""
    for h in root.iter("h1"):
        t = flat(h)
        if not 3 <= len(t) <= 200 or H1_SKIP.search(t):
            continue
        ok = True
        for a in [h] + list(h.iterancestors()):
            if a.tag == "header" and h.find(".//a") is None and a.find(".//nav") is None and \
                    not any(len(l.findall(".//a")) >= 3 for l in a.iter("ul", "ol")):
                continue
            if a.tag in ("header", "nav", "footer") or H1_SKIP.search(cid(a)):
                ok = False
                break
        if ok:
            return t
    return ""


def has_prose(text):
    return any(len(p.split()) >= 25 and re.search(r"[.!?]$", p.strip()) for p in text.split("\n"))


# ---------------------------------------------------------------- extraction

def put_back(main, whole):
    """Paragraphs of the whole page holding a token that main-content extraction dropped go back after the nearest
    kept paragraph before them. It only adds: what main-content kept is never changed."""
    paras = [p for p in re.split(r"\n\s*\n", main) if p.strip()]
    kept = {" ".join(p.split()) for p in paras}
    have = set(TOKEN.findall(main)) | {t for t in TOKEN.findall(whole) if t[0] == "T"}   # tables are not put back
    after, anchor = {}, None
    for p in (p for p in re.split(r"\n\s*\n", whole) if p.strip()):
        key = " ".join(p.split())
        if key in kept:
            anchor = key
        elif set(TOKEN.findall(p)) - have:
            after.setdefault(anchor, []).append(p.strip("\n"))
            have |= set(TOKEN.findall(p))
    out = after.get(None, [])[:]
    for p in paras:
        out.append(p)
        out += after.get(" ".join(p.split()), [])
    return "\n\n".join(out)


def render(text, items):
    def sub(m):
        kind, body, lang = items[int(m.group(2))]
        if kind == "T":
            return f"\n\n{body}\n\n"
        if kind == "C":
            fence = "```"
            while fence in body:
                fence += "`"
            return f"\n\n{fence}{lang}\n{body}\n{fence}\n\n"
        if kind == "D" or "\n" in body or re.search(r"\\begin\{(align|equation|gather|cases|array)", body):
            return f"\n\n$$\n{body}\n$$\n\n"
        return f"${body}$"
    # inline maths went in as " token ", so no space is left before punctuation or after an opening bracket
    text = re.sub(r"(XQZM\d{5}XQZ) +(?=[.,;:!?)\]])", r"\1", re.sub(r"(?<=[(\[]) +(XQZM)", r"\1", text))
    text = TOKEN.sub(sub, text)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


MARKERS = ("<pre", "<code", "<kbd", "<samp", "math", "katex", "mjx-", "latex", "mimetex", "codecogs", "data-expr",
           "highlight", "codemirror", "prettyprint", "geshi", "hljs", "sourcecode")


def extract(html, main_content=True, cleanup=True):
    """The page's text with maths as $LaTeX$ and code in ``` fences. cleanup=False: only that, otherwise exactly
    Resiliparse's output; cleanup=True also removes page chrome, writes data tables as Markdown, takes out tag and
    category lists, and puts the page's title back when extraction cut it."""
    if isinstance(html, bytes):
        html = bytes_to_str(html, detect_encoding(html))
    low = html.lower()
    if not cleanup and not any(m in low for m in MARKERS):   # no maths or code: plain Resiliparse, at its own speed
        return extract_plain_text(html, main_content=main_content, **OPTS)
    try:
        # lxml's parser (libxml2) repairs broken markup by older rules than a browser, and Resiliparse's main-content
        # step can then see another page. Written out by Resiliparse's own HTML5 parser first, both see the same tree
        root = lxml.html.fromstring(HTMLTree.parse(html).document.html or html)
    except (etree.ParserError, ValueError):
        return extract_plain_text(html, main_content=main_content, **OPTS)
    store = Store()
    math_pass(root, store)
    code_pass(root, store)
    for fig in root.iter("figure", "figcaption"):
        fig.tag = "div"   # Resiliparse skips <figure>, and Jekyll and Hugo put every code block in one
    unpruned, h1, taxo, byline = None, "", [], None
    if cleanup:
        h1 = page_h1(root)
        unpruned = lxml.html.tostring(root, encoding="unicode")
        prune(root)
        table_pass(root, store)
        taxo = note_taxonomy(root)
        byline = note_bylines(root)
    page = lxml.html.tostring(root, encoding="unicode")
    text = extract_plain_text(page, main_content=main_content, **OPTS)
    whole = extract_plain_text(page, main_content=False, **OPTS) if main_content else text
    if cleanup and main_content and len(text.strip()) < .2 * len(whole.strip()) and len(text.strip()) < 300:
        text = whole   # main-content extraction can discard short pages: the pruned page is already clean
    elif main_content and len({t for t in TOKEN.findall(text) if t[0] != "T"}) < \
            len({t for t in TOKEN.findall(whole) if t[0] != "T"}):
        text = put_back(text, whole)   # main content dropped some maths or code
    if cleanup and len(text.strip()) < 100 and unpruned:
        # pruning took (nearly) everything: some themes wrap the whole page in a "modal" or "drawer" block
        alt = extract_plain_text(unpruned, main_content=True, **OPTS) or extract_plain_text(unpruned, **OPTS)
        if len(alt.strip()) > 3 * len(text.strip()) + 100 and has_prose(alt):
            text = alt
    if taxo:
        text = unmark_taxonomy(text, taxo)
    if byline is not None:
        text = unmark_bylines(text, byline)
    text = render(text, store.items)
    if h1 and text.strip() and h1[:60].lower() not in text[:2000].lower():
        text = h1 + "\n\n" + text   # the page's title was cut with its header block
    return text


if __name__ == "__main__":
    print(extract(open(sys.argv[1], "rb").read()))
