import re
from collections.abc import Callable
from functools import cache
from typing import Any, Literal, Protocol

from transcribe.model import (
    ExactProtocol,
    Layout,
    Record,
    Request,
    Result,
    Speech,
    Word,
)


class _HtmlConverter(Protocol):
    def convert_soup(self, soup: Any) -> str: ...
    def process_tag(self, node: Any, parent_tags: set[str] | None = None) -> str: ...


PICTURES = {"Image", "Figure", "Diagram", "Chemical-Block"}
SYMBOLS = {
    "^{\\circ}": "°",
    "^\\circ": "°",
    "\\%": "%",
    "\\times": "×",
    "\\pm": "±",
    "\\approx": "≈",
    "\\leq": "≤",
    "\\geq": "≥",
    "\\le": "≤",
    "\\ge": "≥",
    "\\,": " ",
    "\\ ": " ",
    "~": " ",
}
COMMANDS = re.compile(
    "|".join(
        re.escape(c) + ("(?![A-Za-z])" if c[-1].isalpha() else "") for c in SYMBOLS
    )
)
_MATH_RAW = re.compile(r"(<math\b[^>]*>)(.*?)(</math>)", re.DOTALL | re.IGNORECASE)


class DocumentRecord(Record):
    schema_version: ExactProtocol = 1
    revision: str
    page: int
    text: str
    html: str
    width: int
    height: int
    warnings: list[str]


class SpeechRecord(Record):
    schema_version: ExactProtocol = 1
    revision: str
    language: Literal["en", "es"]
    start: float
    end: float
    text: str
    words: list[Word]
    warnings: list[str]


@cache
def _converter() -> _HtmlConverter:
    from markdownify import MarkdownConverter

    base_cls: Any = MarkdownConverter
    base_process_tag: Callable[..., str] = base_cls.process_tag

    class Converter(MarkdownConverter):
        def process_tag(self, node: Any, parent_tags: set[str] | None = None) -> str:
            if node.name == "table":
                return self.convert_table(node, "", parent_tags or set())
            return base_process_tag(self, node, parent_tags=parent_tags)

        def convert_math(self, el, text, parent_tags):
            tex = text.strip()
            plain = re.sub(r"\\text(?:rm)?\{([^{}]*)\}", r"\1", tex)
            plain = COMMANDS.sub(lambda command: SYMBOLS[command[0]], plain)
            if not re.search(r"[\\^_{}]", plain):
                return plain
            if el.get("display") == "block":
                return f"\n\n$${tex}$$\n\n"
            return f"${tex}$"

        def convert_table(self, el, text, parent_tags):
            for math_el in el.find_all("math"):
                math_el.replace_with(
                    self.convert_math(math_el, math_el.get_text(), set()).strip()
                )
            for tag in [el, *el.find_all(True)]:
                tag.attrs = {
                    k: v for k, v in tag.attrs.items() if k in ("colspan", "rowspan")
                }
            return f"\n\n{el}\n\n"

        def convert_input(self, el, text, parent_tags):
            return "☑" if el.has_attr("checked") else "☐"

    return Converter(
        heading_style="ATX",
        bullets="-",
        escape_misc=False,
        escape_underscores=False,
        escape_asterisks=False,
        sub_symbol="<sub>",
        sup_symbol="<sup>",
    )


def render(
    request: Request,
    page: int,
    result: Result,
    jsonl: bool,
    *,
    is_white: Callable[[], bool] | None = None,
) -> str:
    if isinstance(result, Speech):
        return speech(request, result, jsonl)
    return document(request, page, result, jsonl, is_white)


def document(
    request: Request,
    page: int,
    layout: Layout,
    jsonl: bool,
    is_white: Callable[[], bool] | None,
) -> str:
    text = markdown(layout.html)
    if (
        is_white is not None
        and text.startswith("> [Picture")
        and all(not line or line.startswith(">") for line in text.splitlines())
        and is_white()
    ):
        text = ""
    if jsonl:
        record = DocumentRecord(
            revision=request.revision,
            page=page,
            text=text,
            html=layout.html,
            width=layout.width,
            height=layout.height,
            warnings=layout.warnings,
        )
        return record.model_dump_json() + "\n"
    blocks = [f"> [{' '.join(warning.split())}]" for warning in layout.warnings]
    blocks += [text] if text else []
    if request.kind == "pdf":
        gap = "" if page == request.pages[0] else "\n"
        return gap + "\n\n".join([f"## Page {page}", *blocks]) + "\n"
    return "\n\n".join(blocks) + "\n" if blocks else ""


def speech(request: Request, result: Speech, jsonl: bool) -> str:
    if result.language is None:
        return ""

    def shift(seconds: float) -> float:
        return round(seconds + request.offset, 3)

    lines = []
    for segment in result.segments:
        start, text = shift(segment.start), " ".join(segment.text.split())
        if jsonl:
            record = SpeechRecord(
                revision=request.revision,
                language=result.language,
                start=start,
                end=shift(segment.end),
                text=text,
                words=[
                    Word(word=w.word, start=shift(w.start), end=shift(w.end))
                    for w in segment.words
                ],
                warnings=result.warnings,
            )
            lines.append(record.model_dump_json())
        elif text:
            lines.append(f"{stamp(start)} {text}")
    return "".join(f"{line}\n" for line in lines)


def stamp(seconds: float) -> str:
    whole = int(seconds)
    return f"[{whole // 3600:02d}:{whole % 3600 // 60:02d}:{whole % 60:02d}]"


def _protect_math(layout: str) -> str:
    return _MATH_RAW.sub(
        lambda m: m.group(1) + m.group(2).replace("<", "&lt;") + m.group(3),
        layout,
    )


def markdown(layout: str) -> str:
    from bs4 import BeautifulSoup, Comment, Doctype, NavigableString, Tag

    converter = _converter()
    soup = BeautifulSoup(_protect_math(layout), "html.parser")
    for link in soup.find_all("a"):
        link.unwrap()
    blocks: list[str] = []
    for child in list(soup.contents):
        if isinstance(child, (Comment, Doctype)):
            continue
        if isinstance(child, NavigableString):
            text = str(child).strip()
            if text:
                blocks.append(text)
            continue
        if not isinstance(child, Tag):
            continue
        label = child.get("data-label", "") if child.name == "div" else ""
        if label == "Blank-Page":
            continue
        images = child.find_all("img")
        alts = [" ".join(str(image.get("alt", "")).split()) for image in images]
        for image in images:
            image.decompose()
        body = converter.convert_soup(child).strip()
        if label in PICTURES:
            alt = "; ".join(a for a in alts if a)
            named = set(re.findall(r"\w+", alt.lower()))
            if named and len(
                named & set(re.findall(r"\w+", body.lower()))
            ) >= 0.7 * len(named):
                alt = ""
            note = "[Picture" + (f": {alt}" if alt else "") + "]"
            blocks.append(quote(note + (f"\n\n{body}" if body else "")))
        elif body:
            blocks.append(body)
    return tidy("\n\n".join(blocks))


def quote(text: str) -> str:
    return "\n".join(f"> {line}" if line else ">" for line in text.splitlines())


def tidy(text: str) -> str:
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()
