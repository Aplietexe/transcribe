import html as html_lib
import json
import re

from bs4 import BeautifulSoup
from hypothesis import given, settings
from hypothesis import strategies as st

from transcribe.model import ASR, OCR, Layout, Request, Segment, Speech, Word
from transcribe.render import _protect_math, markdown, render

DIGEST = "d" * 64
BOOK = Request(protocol=1, digest=DIGEST, kind="pdf", pages=(1, 2, 3))
PHOTO = Request(protocol=1, digest=DIGEST, kind="image", pages=(1,))
LECTURE = Request(protocol=1, digest=DIGEST, kind="speech", pages=(1,), offset=3598.5)

THEOREM = (
    '<div data-bbox="10 10 90 20" data-label="Section-Header"><h1>Teorema 1</h1></div>'
    '<div data-label="Text"><p>Para todo <math>x \\leq 5</math> y <math>a \\le b</math>'
    " vale <math>\\left( \\frac{a}{b} \\right) \\le 1</math> y <math>y \\leqslant 2</math>.</p></div>"
    '<div data-label="Equation-Block"><math display="block">\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}</math></div>'
    '<div data-label="Text"><p>La temperatura es <math>20^{\\circ}\\text{C}</math>.</p></div>'
)
BLANK = '<div data-label="Blank-Page"></div>'
GRADES = (
    '<div data-label="Table"><table border="1" class="grid"><tr><th colspan="2" style="x">Notas</th></tr>'
    "<tr><td>Ana</td><td>9</td></tr></table></div>"
    '<div data-label="Figure"><img alt="Diagrama de  flujo del algoritmo"/><p>Figura 2: flujo</p></div>'
)
TRUNCATED = "Chandra stopped at its output limit: text may be missing"


def layout(html: str, warnings: list[str] | None = None) -> Layout:
    return Layout(html=html, width=2550, height=3300, warnings=warnings or [])


def test_book_markdown_has_every_selected_page_in_order():
    pages = [layout(THEOREM), layout(BLANK), layout(GRADES, [TRUNCATED])]
    text = "".join(render(BOOK, n, page, False) for n, page in zip(BOOK.pages, pages))
    assert text == (
        "## Page 1\n"
        "\n"
        "# Teorema 1\n"
        "\n"
        "Para todo x ≤ 5 y a ≤ b vale $\\left( \\frac{a}{b} \\right) \\le 1$ y $y \\leqslant 2$.\n"
        "\n"
        "$$\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}$$\n"
        "\n"
        "La temperatura es 20°C.\n"
        "\n"
        "## Page 2\n"
        "\n"
        "## Page 3\n"
        "\n"
        "> [Chandra stopped at its output limit: text may be missing]\n"
        "\n"
        '<table><tr><th colspan="2">Notas</th></tr><tr><td>Ana</td><td>9</td></tr></table>\n'
        "\n"
        "> [Picture: Diagrama de flujo del algoritmo]\n"
        ">\n"
        "> Figura 2: flujo\n"
    )


def test_mixed_top_level_html_never_drops_siblings():
    raw = '<div data-label="Text"><p>Alpha</p></div><p>Bravo</p>Charlie<!-- ignored -->'
    assert markdown(raw) == "Alpha\n\nBravo\n\nCharlie"


def test_entities_decoded_once_and_tables_preserve_valid_html():
    table_html = (
        '<div data-label="Table"><table><tr>'
        "<td>a &lt; b &amp; vector&lt;int&gt; &lt;script&gt;</td>"
        "<td><math>x \\leq 5</math></td>"
        "</tr></table></div>"
    )
    rendered = markdown(table_html)
    soup = BeautifulSoup(rendered, "html.parser")
    assert soup.find("script") is None and soup.find("int") is None
    cells = [td.get_text() for td in soup.find_all("td")]
    assert cells == ["a < b & vector<int> <script>", "x ≤ 5"]

    prose = '<div data-label="Text"><p>cut&amp;copy and &amp;lt;b&amp;gt;</p></div>'
    assert markdown(prose) == "cut&copy and &lt;b&gt;"

    math_lt = '<div data-label="Text"><p>Check <math>a<b</math> and <math>x<y<z</math>.</p></div>'
    assert markdown(math_lt) == "Check a<b and x<y<z."


def test_checkboxes_links_alt_dedup_and_white_image_suppression():
    raw = (
        '<div data-label="Text"><p>'
        '<input type="checkbox" checked/> Yes '
        '<input type="checkbox"/> No '
        '<a href="https://example.com">Link</a>'
        "</p></div>"
    )
    assert markdown(raw) == "☑ Yes ☐ No Link"

    # 6 of 10 alt words repeated in body (60% < 70%) -> alt kept
    kept = (
        '<div data-label="Figure">'
        '<img alt="one two three four five six seven eight nine ten"/>'
        "<p>one two three four five six</p></div>"
    )
    assert "[Picture: one two three four five six seven eight nine ten]" in markdown(
        kept
    )

    # 7 of 10 alt words repeated in body (70% >= 70%) -> alt suppressed
    dropped = (
        '<div data-label="Figure">'
        '<img alt="one two three four five six seven eight nine ten"/>'
        "<p>one two three four five six seven</p></div>"
    )
    assert markdown(dropped) == "> [Picture]\n>\n> one two three four five six seven"

    # is_white is skipped lazily when prose is present, and suppresses picture-only white image
    calls = 0

    def check_white() -> bool:
        nonlocal calls
        calls += 1
        return True

    pic_only = layout('<div data-label="Image"><img alt="Blank"/><p>White</p></div>')
    assert render(PHOTO, 1, pic_only, False, is_white=check_white) == ""
    assert calls == 1
    jsonl_rec = json.loads(render(PHOTO, 1, pic_only, True, is_white=check_white))
    assert jsonl_rec["text"] == "" and jsonl_rec["html"] == pic_only.html

    calls = 0
    mixed = layout(
        '<div data-label="Image"><img alt="Fig"/></div><div data-label="Text"><p>Prose</p></div>'
    )
    assert "Prose" in render(PHOTO, 1, mixed, False, is_white=check_white)
    assert calls == 0


def test_partial_selection_starts_with_its_first_heading():
    selection = BOOK.model_copy(update={"pages": (2, 3)})
    assert render(selection, 2, layout(BLANK), False) == "## Page 2\n"
    assert render(selection, 3, layout(BLANK), False) == "\n## Page 3\n"


def test_document_record_carries_page_layout_and_markdown():
    line = render(BOOK, 3, layout(GRADES, [TRUNCATED]), True)
    assert line.endswith("}\n") and line.count("\n") == 1
    assert json.loads(line) == {
        "schema_version": 1,
        "revision": OCR,
        "page": 3,
        "text": '<table><tr><th colspan="2">Notas</th></tr><tr><td>Ana</td><td>9</td></tr></table>\n'
        "\n"
        "> [Picture: Diagrama de flujo del algoritmo]\n"
        ">\n"
        "> Figura 2: flujo",
        "html": GRADES,
        "width": 2550,
        "height": 3300,
        "warnings": [TRUNCATED],
    }


def test_blank_page_still_gets_a_record():
    assert json.loads(render(BOOK, 2, layout(BLANK), True))["text"] == ""


def test_image_markdown_has_no_page_heading():
    assert (
        render(PHOTO, 1, layout('<div data-label="Text"><p>Hola</p></div>'), False)
        == "Hola\n"
    )
    assert render(PHOTO, 1, layout(BLANK), False) == ""
    assert render(PHOTO, 1, layout(BLANK, [TRUNCATED]), False) == f"> [{TRUNCATED}]\n"


@settings(deadline=None)
@given(
    st.lists(
        st.tuples(
            st.sampled_from(["div", "p", "table", "bare", "math"]),
            st.sampled_from(["&lt;tag&gt;", "a&amp;b", "teorema", "x<y", "cut&copy"]),
        ),
        min_size=1,
        max_size=6,
    )
)
def test_markdown_preserves_every_block_marker_in_order(items):
    parts = []
    markers = []
    for idx, (kind, extra) in enumerate(items):
        marker = f"TOK{idx}Z"
        markers.append(marker)
        escaped = html_lib.escape(f"{marker} {extra}")
        if kind == "div":
            parts.append(f'<div data-label="Text"><p>{escaped}</p></div>')
        elif kind == "p":
            parts.append(f"<p>{escaped}</p>")
        elif kind == "table":
            parts.append(f"<table><tr><td>{escaped}</td></tr></table>")
        elif kind == "math":
            parts.append(
                f'<div data-label="Text"><p><math>{marker} < 5</math></p></div>'
            )
        else:
            parts.append(f" {escaped} ")
    out = markdown("".join(parts))
    positions = [out.index(m) for m in markers]
    assert positions == sorted(positions)
    assert "\n\n\n" not in out


def lecture() -> Speech:
    return Speech(
        language="es",
        segments=[
            Segment(
                start=0.2,
                end=1.4,
                text=" Buenos días. ",
                words=[
                    Word(word="Buenos", start=0.2, end=0.6),
                    Word(word="días.", start=0.7, end=1.4),
                ],
            ),
            Segment(start=1.45, end=1.45, text="  ", words=[]),
            Segment(start=1.5, end=3.25, text="Hoy\nvemos  límites.", words=[]),
        ],
        warnings=["no alignment for 1 word"],
    )


def test_speech_lines_are_stamped_on_the_source_timeline():
    assert render(LECTURE, 1, lecture(), False) == (
        "[00:59:58] Buenos días.\n[01:00:00] Hoy vemos límites.\n"
    )


def test_speech_records_shift_segments_and_words_by_the_offset():
    lines = render(LECTURE, 1, lecture(), True).splitlines(keepends=True)
    assert len(lines) == 3 and all(line.endswith("}\n") for line in lines)
    assert "días" in lines[0]
    assert json.loads(lines[0]) == {
        "schema_version": 1,
        "revision": ASR,
        "language": "es",
        "start": 3598.7,
        "end": 3599.9,
        "text": "Buenos días.",
        "words": [
            {"word": "Buenos", "start": 3598.7, "end": 3599.1},
            {"word": "días.", "start": 3599.2, "end": 3599.9},
        ],
        "warnings": ["no alignment for 1 word"],
    }
    assert json.loads(lines[2])["start"] == 3600.0


def test_silent_recording_renders_nothing():
    silence = Speech(language="en", segments=[])
    assert render(LECTURE, 1, silence, False) == ""
    assert render(LECTURE, 1, silence, True) == ""


segments = st.lists(
    st.tuples(
        st.floats(0, 400_000, allow_nan=False),
        st.floats(0.01, 600, allow_nan=False),
        st.lists(st.sampled_from(["la", "derivada", "es", "cero", "π"]), min_size=1),
    ),
    max_size=5,
)


@settings(deadline=None)
@given(segments, st.floats(0, 100_000, allow_nan=False))
def test_both_modes_place_each_segment_and_word_at_offset_plus_start(parts, offset):
    request = LECTURE.model_copy(update={"offset": offset})
    built = []
    for start, length, words in parts:
        step = length / len(words)
        timed = [
            Word(word=w, start=start + i * step, end=start + (i + 1) * step)
            for i, w in enumerate(words)
        ]
        built.append(
            Segment(start=start, end=start + length, text=" ".join(words), words=timed)
        )
    result = Speech(language="en", segments=built)
    lines = render(request, 1, result, False).splitlines()
    records = [
        json.loads(line) for line in render(request, 1, result, True).splitlines()
    ]
    assert len(lines) == len(records) == len(parts)
    for line, record, (start, _, words) in zip(lines, records, parts):
        assert abs(record["start"] - (start + offset)) <= 0.0005
        assert len(record["words"]) == len(words)
        for w in record["words"]:
            assert w["start"] <= w["end"]
            assert w["start"] >= record["start"] - 0.001
        stamp = re.fullmatch(r"\[(\d{2,}):(\d{2}):(\d{2})\] (.*)", line)
        assert stamp is not None and stamp[4] == record["text"] == " ".join(words)
        seconds = int(stamp[1]) * 3600 + int(stamp[2]) * 60 + int(stamp[3])
        assert seconds <= record["start"] < seconds + 1


def test_silent_auto_recording_has_no_invented_language_or_segment():
    silence = Speech(language=None, segments=[], warnings=["no speech detected"])
    for structured in (True, False):
        assert render(LECTURE, 1, silence, structured) == ""


def test_unclosed_math_and_deep_nesting_stay_linear_without_recursion_error():
    unclosed_lt = "<p>" + "<math>x<y " * 2000 + "</p>"
    assert _protect_math(unclosed_lt) == unclosed_lt
    assert markdown(unclosed_lt) == "x" * 2000

    no_gt = "<math " * 2000
    assert _protect_math(no_gt) == no_gt
    assert markdown(no_gt) == ""
    assert _protect_math("</math>" + no_gt) == "</math>" + no_gt

    # Closed math followed by unclosed math protects only the closed pair.
    mixed = "<math>a<b</math>" + "<math>x<y " * 1000
    assert _protect_math(mixed) == "<math>a&lt;b</math>" + "<math>x<y " * 1000

    # Length-changing Unicode casefold (Turkish İ) must not shift math indices.
    turkish = "<div><p>\u0130stanbul <Math>a < b</MATH> \u0130</p></div>"
    assert _protect_math(turkish) == (
        "<div><p>\u0130stanbul <Math>a &lt; b</MATH> \u0130</p></div>"
    )
    assert markdown(turkish) == "\u0130stanbul a < b \u0130"

    # Unclosed sibling <math> and deeply nested malformed HTML never hit RecursionError.
    assert markdown("<p>" + "<math>x " * 1500 + "</p>") == "x" * 1500
    nested_div = markdown("<div>a " * 1500 + "leaf")
    assert nested_div.startswith("a\n\na\n\n") and nested_div.endswith("\n\na leaf")
    nested_inline = markdown("<p>" + "<b><i>" * 800 + "x")
    assert "x" in nested_inline and nested_inline.startswith("***")


def test_large_links_and_images_unwrap_and_decompose_cleanly():
    n = 1500
    links = "".join(f'<a href="https://example.com/{i}">w{i}</a> ' for i in range(n))
    imgs = "".join(f'<img alt="pic {i}" src="{i}.png"/>' for i in range(300))
    out = markdown(f'<div data-label="Text"><p>{links}{imgs}</p></div>')
    assert out == " ".join(f"w{i}" for i in range(n))

    fig = (
        '<div data-label="Figure">'
        '<img alt="Outer  alt"/>'
        '<table><tr><td><img alt="Inner alt"/>Cell</td></tr></table>'
        "</div>"
    )
    assert markdown(fig) == (
        "> [Picture: Outer alt; Inner alt]\n>\n> <table><tr><td>Cell</td></tr></table>"
    )


def test_complex_tables_preserve_spans_math_entities_and_strip_other_attrs():
    raw = (
        '<div data-label="Table">\n'
        '  <table border="1" class="grid">\n'
        "    <thead>\n"
        "      <tr>\n"
        '        <th rowspan="2" colspan="3" style="x">Hdr</th>\n'
        '        <th colspan="" rowspan>Empty</th>\n'
        "      </tr>\n"
        "    </thead>\n"
        "    <tbody>\n"
        "      <tr>\n"
        '        <td colspan=\'a"b&c<d>e\'><a href="u">hi</a><br/>x<img alt="y"/></td>\n'
        '        <td><math>x \\leq 5</math> <math display="block">\\alpha < \\beta</math></td>\n'
        '        <td><input checked/><!-- note --><table><tr><td colspan="2">in</td></tr></table></td>\n'
        "      </tr>\n"
        "    </tbody>\n"
        "  </table>\n"
        "</div>"
    )
    assert markdown(raw) == (
        "<table>\n"
        "<thead>\n"
        "<tr>\n"
        '<th colspan="3" rowspan="2">Hdr</th>\n'
        '<th colspan="" rowspan="">Empty</th>\n'
        "</tr>\n"
        "</thead>\n"
        "<tbody>\n"
        "<tr>\n"
        "<td colspan='a\"b&amp;c&lt;d&gt;e'>hi<br/>x</td>\n"
        "<td>x ≤ 5 $$\\alpha &lt; \\beta$$</td>\n"
        '<td><input/><!-- note --><table><tr><td colspan="2">in</td></tr></table></td>\n'
        "</tr>\n"
        "</tbody>\n"
        "</table>"
    )

    # Unclosed table inside div still closes cleanly when div closes.
    assert markdown("<div><table><tr><td>unclosed</div><div><p>after</p></div>") == (
        "<table><tr><td>unclosed</td></tr></table>\n\nafter"
    )


def test_html_to_markdown_formatting_and_edge_cases():
    # Headings, lists (ul + ol with start + nested + bare text after), blockquote, pre/code, dl
    rich = (
        "<!DOCTYPE html>"
        "<div><h1>Title\n  One</h1><h7>Clamped</h7>"
        "<ul><li><p>First</p><p>Second</p></li>"
        '<li>Two<ol start="3"><li>Three</li><li>Four</li></ol></li></ul>'
        "After list"
        "<blockquote><p>Q1</p><p>Q2</p></blockquote>"
        "<pre><code>  def f(x):\n    return x &lt; 1\n</code></pre>"
        "<pre><b>raw</b> <i>text</i></pre>"
        "<p>a<b> bold </b>b<i> it </i>c<del>del</del>dH<sub>2</sub>O x<sup>2</sup> "
        "<q>q</q> <code>a ` b</code></p>"
        "<hr/><p>l1<br>l2<br/>l3</p>"
        "<dl><dt>Term\n A</dt><dd><p>D1</p><p>D2</p></dd></dl>"
        "<figure><figcaption>Cap</figcaption></figure>"
        "<script>ignored()</script><style>body{}</style>"
        '<video src="v.mp4" poster="p.png">Watch</video>'
        "</div>"
    )
    assert markdown(rich) == (
        "# Title One\n\n"
        "###### Clamped\n\n"
        "- First\n\n"
        "  Second\n"
        "- Two\n"
        "  3. Three\n"
        "  4. Four\n\n"
        "After list\n"
        "> Q1\n>\n> Q2\n\n"
        "```\n  def f(x):\n    return x < 1\n```\n\n"
        "```\nraw text\n```\n\n"
        'a **bold** b *it* c~~del~~dH<sub>2</sub>O x<sup>2</sup> "q" `` a ` b ``\n\n'
        "---\n\n"
        "l1\nl2\nl3\n\n"
        "Term A\n"
        ":   D1\n\n"
        "    D2\n\n"
        "Cap\n\n"
        "[![Watch](p.png)](v.mp4)"
    )

    # Blank-Page with unclosed inner tag still terminates at </div>; nested Blank-Page is kept.
    assert (
        markdown(
            '<div data-label="Blank-Page"><p>ignored</div>'
            '<div data-label="Text"><div data-label="Blank-Page"><p>kept</p></div></div>'
        )
        == "kept"
    )

    # Top-level <img>, top-level <a> separation, <h0>/<h²>, Unicode digits, and LaTeX word boundaries
    assert markdown('<img alt="pic" src="a.png"/>') == "![pic](a.png)"
    assert markdown('<a href="x">hello</a><a href="y">world</a>') == "hello\n\nworld"
    assert markdown('before<a href="x">mid</a>after') == "before\n\nmid\n\nafter"
    assert markdown("<div><h0>Zero</h0><h²>Sup</h²></div>") == "# Zero\n\nSup"
    assert (
        markdown('<div><ol start="²"><li>a</li><li>b</li></ol></div>') == "1. a\n2. b"
    )
    assert (
        markdown('<div><tr><td colspan="²">x</td></tr></div>') == "|  |\n| --- |\n| x |"
    )
    assert (
        markdown(
            "<div><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></div>"
        )
        == "| A | B |\n| --- | --- |\n| 1 | 2 |"
    )
    assert (
        markdown(
            "<div><thead><tr><td>A</td><td>B</td></tr></thead>"
            "<tbody><tr><td>1</td><td>2</td></tr></tbody></div>"
        )
        == "| A | B |\n| --- | --- |\n| 1 | 2 |"
    )
    assert (
        markdown(
            "<table><tr><td><style>div > p & a</style>"
            "<script>a < b & c > d</script></td></tr></table>"
        )
        == "<table><tr><td><style>div > p & a</style>"
        "<script>a < b & c > d</script></td></tr></table>"
    )
    assert markdown("<div>" * 1000 + '<source src="x"/>' * 1000 + "ok") == "ok"
    assert (
        markdown(
            "<p><math>\\leadsto</math> <math>\\geodesic</math> <math>\\le 5</math></p>"
        )
        == "$\\leadsto$ $\\geodesic$ ≤ 5"
    )
