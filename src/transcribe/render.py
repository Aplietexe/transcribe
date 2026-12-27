import re
from collections.abc import Callable
from html.parser import HTMLParser
from typing import Literal

from transcribe.model import (
    ExactProtocol,
    Layout,
    Record,
    Request,
    Result,
    Speech,
    Word,
)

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

_MATH_START = re.compile(r"<math\b", re.IGNORECASE)
_MATH_CLOSE = re.compile(r"</math>", re.IGNORECASE)
_TEX_TEXT = re.compile(r"\\text(?:rm)?\{([^{}]*)\}")
_TEX_COMPLEX = re.compile(r"[\\^_{}]")
_WORD_RE = re.compile(r"\w+")
_MANY_NEWLINES = re.compile(r"\n{3,}")
_RE_WS = re.compile(r"[\t ]+")
_RE_ALL_WS = re.compile(r"[\t \r\n]+")
_RE_NEWLINE_WS = re.compile(r"(?<![\t \r\n])[\t \r\n]*[\r\n][\t \r\n]*")
_RE_PRE_LSTRIP = re.compile(r"^[ \n]*\n")
_RE_BACKTICKS = re.compile(r"`+")

_EMPTY_ELEMENTS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "keygen",
        "link",
        "menuitem",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
        "basefont",
        "bgsound",
        "command",
        "frame",
        "image",
        "isindex",
        "nextid",
        "spacer",
    }
)
_BLOCK_INSIDE = frozenset(
    {
        "p",
        "blockquote",
        "article",
        "div",
        "section",
        "ol",
        "ul",
        "li",
        "dl",
        "dt",
        "dd",
        "table",
        "thead",
        "tbody",
        "tfoot",
        "tr",
        "td",
        "th",
    }
)
_PRE_WS_TAGS = frozenset({"pre", "textarea"})
_NOFORMAT_TAGS = frozenset({"pre", "code", "kbd", "samp"})
_INLINE_WRAP: dict[str, tuple[str, str]] = {
    "b": ("**", "**"),
    "strong": ("**", "**"),
    "em": ("*", "*"),
    "i": ("*", "*"),
    "del": ("~~", "~~"),
    "s": ("~~", "~~"),
    "sub": ("<sub>", "</sub>"),
    "sup": ("<sup>", "</sup>"),
}
_CONVERT_TAGS = frozenset(
    {
        *_INLINE_WRAP,
        "blockquote",
        "br",
        "caption",
        "code",
        "dd",
        "div",
        "article",
        "section",
        "dl",
        "dt",
        "figcaption",
        "hr",
        "img",
        "input",
        "kbd",
        "li",
        "math",
        "ol",
        "p",
        "pre",
        "q",
        "samp",
        "script",
        "style",
        "table",
        "td",
        "th",
        "tr",
        "ul",
        "video",
    }
)

_TEXT = 0
_TAG = 1
_LIST = 2
_COMMENT = 3

type _Payload = str | list[_Payload]
type _Child = tuple[int, str, _Payload]
_COMMENT_NODE: _Child = (_COMMENT, "", "")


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


class _Frame:
    __slots__ = ("children", "meta", "tag")

    def __init__(self, tag: str, meta: object = None) -> None:
        self.tag = tag
        self.children: list[_Child] = []
        self.meta = meta


def _heading_level(tag: str) -> int | None:
    if len(tag) >= 2 and tag[0] == "h" and tag[1].isascii() and tag[1].isdigit():
        end = 2
        while end < len(tag) and tag[end].isascii() and tag[end].isdigit():
            end += 1
        return int(tag[1:end])
    return None


def _should_remove_inside(tag: str) -> bool:
    return tag in _BLOCK_INSIDE or (
        len(tag) >= 2 and tag[0] == "h" and tag[1].isascii() and tag[1].isdigit()
    )


def _should_remove_outside(tag: str) -> bool:
    return tag == "pre" or _should_remove_inside(tag)


def _attr(attrs: list[tuple[str, str | None]], name: str) -> str | None:
    found: str | None = None
    for key, value in attrs:
        if key == name:
            found = "" if value is None else value
    return found


def _has_attr(attrs: list[tuple[str, str | None]], name: str) -> bool:
    return any(key == name for key, _ in attrs)


def _escape_html(text: str) -> str:
    if "&" in text:
        text = text.replace("&", "&amp;")
    if "<" in text:
        text = text.replace("<", "&lt;")
    if ">" in text:
        text = text.replace(">", "&gt;")
    return text


def _format_attr(name: str, value: str) -> str:
    escaped = _escape_html(value)
    if '"' in escaped and "'" not in escaped:
        return f" {name}='{escaped}'"
    if '"' in escaped:
        escaped = escaped.replace('"', "&quot;")
    return f' {name}="{escaped}"'


def _format_table_attrs(attrs: list[tuple[str, str | None]]) -> str:
    if not attrs:
        return ""
    colspan: str | None = None
    rowspan: str | None = None
    for key, value in attrs:
        if key == "colspan":
            colspan = "" if value is None else value
        elif key == "rowspan":
            rowspan = "" if value is None else value
    if colspan is None and rowspan is None:
        return ""
    out = ""
    if colspan is not None:
        out += _format_attr("colspan", colspan)
    if rowspan is not None:
        out += _format_attr("rowspan", rowspan)
    return out


def _format_math(text: str, display: str | None) -> str:
    tex = text.strip()
    if (
        "\\" not in tex
        and "~" not in tex
        and "^" not in tex
        and "_" not in tex
        and "{" not in tex
        and "}" not in tex
    ):
        return tex
    plain = _TEX_TEXT.sub(r"\1", tex) if "\\" in tex else tex
    plain = COMMANDS.sub(lambda command: SYMBOLS[command[0]], plain)
    if not _TEX_COMPLEX.search(plain):
        return plain
    if display == "block":
        return f"\n\n$${tex}$$\n\n"
    return f"${tex}$"


def _chomp(text: str) -> tuple[str, str, str]:
    prefix = " " if text and text[0] == " " else ""
    suffix = " " if text and text[-1] == " " else ""
    return prefix, suffix, text.strip()


def _flatten(payload: _Payload) -> str:
    if isinstance(payload, str):
        return payload
    out: list[str] = []
    stack: list[_Payload] = [payload]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            out.append(item)
        else:
            stack.extend(reversed(item))
    return "".join(out)


def _collapse_newlines(parts: list[str]) -> str:
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    out: list[str] = []
    prev_trail = ""
    for piece in parts:
        if piece[0] == "\n":
            stripped_l = piece.lstrip("\n")
            lead = piece[: len(piece) - len(stripped_l)]
        else:
            stripped_l = piece
            lead = ""
        if stripped_l and stripped_l[-1] == "\n":
            content = stripped_l.rstrip("\n")
            trail = stripped_l[len(content) :]
        else:
            content = stripped_l
            trail = ""
        if prev_trail and lead:
            lead = "\n" * min(2, max(len(prev_trail), len(lead)))
            prev_trail = ""
        if prev_trail:
            out.append(prev_trail)
        if lead:
            out.append(lead)
        if content:
            out.append(content)
        prev_trail = trail
    if prev_trail:
        out.append(prev_trail)
    return "".join(out)


def _collapse_ascii_ws(text: str) -> str:
    if text.strip(" \n\r\t\f"):
        return text
    return "\n" if "\n" in text else " "


class _HTMLToMarkdown(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self._stack: list[_Frame] = []
        self._open_counts: dict[str, int] = {}
        self._text_buf: list[str] = []

        self._skip_depth = 0
        self._top_label = ""
        self._top_alts: list[str] = []
        self._top_has_tag = False

        self._pre_depth = 0
        self._pre_ws_depth = 0
        self._noformat_depth = 0
        self._inline_depth = 0
        self._li_depth = 0
        self._video_stack: list[_Frame] = []
        self._tr_stack: list[_Frame] = []

        self._table_depth = 0
        self._table_buf: list[str] = []
        self._table_stack: list[str] = []
        self._table_counts: dict[str, int] = {}
        self._table_math_open = False
        self._table_math_display: str | None = None
        self._table_math_buf: list[str] = []

    def _flush_text(self) -> None:
        buf = self._text_buf
        if not buf:
            return
        text = buf.pop() if len(buf) == 1 else "".join(buf)
        if buf:
            buf.clear()
        if self._table_depth > 0:
            if self._pre_ws_depth == 0:
                text = _collapse_ascii_ws(text)
            if self._table_math_open:
                self._table_math_buf.append(text)
            elif self._table_stack and self._table_stack[-1] in ("script", "style"):
                self._table_buf.append(text)
            else:
                self._table_buf.append(_escape_html(text))
            return
        if not self._stack:
            stripped = text.strip()
            if stripped:
                self.blocks.append(stripped)
            return
        if self._pre_ws_depth == 0:
            text = _collapse_ascii_ws(text)
        self._stack[-1].children.append((_TEXT, "", text))

    def _finish_table_math(self) -> None:
        self._table_math_open = False
        rendered = _format_math(
            "".join(self._table_math_buf), self._table_math_display
        ).strip()
        self._table_math_buf.clear()
        self._table_math_display = None
        if rendered:
            self._table_buf.append(_escape_html(rendered))

    def _finish_table(self) -> None:
        html = "".join(self._table_buf)
        self._table_buf.clear()
        self._table_stack.clear()
        self._table_counts.clear()
        self._table_depth = 0
        self._stack.pop()
        self._open_counts["table"] -= 1
        rendered = f"\n\n{html}\n\n"
        self._deliver_closed("table", rendered, is_list=False)

    def _unwind_table(self) -> None:
        self._flush_text()
        if self._table_math_open:
            self._finish_table_math()
        while self._table_stack:
            popped = self._table_stack.pop()
            self._table_buf.append(f"</{popped}>")
            self._table_counts[popped] -= 1
            if popped in _PRE_WS_TAGS:
                self._pre_ws_depth -= 1
        self._finish_table()

    def _record_img_alt(self, attrs: list[tuple[str, str | None]]) -> None:
        alt = _attr(attrs, "alt")
        if alt:
            cleaned = " ".join(alt.split())
            if cleaned:
                self._top_alts.append(cleaned)

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        self._text_buf.append(data)

    def handle_comment(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        self._flush_text()
        if self._table_depth > 0:
            if not self._table_math_open:
                self._table_buf.append(f"<!--{data}-->")
        elif self._stack:
            self._stack[-1].children.append(_COMMENT_NODE)

    def _ignore_markup(self) -> None:
        if self._skip_depth > 0:
            return
        self._flush_text()
        if self._stack and self._table_depth == 0:
            self._stack[-1].children.append(_COMMENT_NODE)

    def handle_decl(self, decl: str) -> None:
        self._ignore_markup()

    def unknown_decl(self, data: str) -> None:
        self._ignore_markup()

    def handle_pi(self, data: str) -> None:
        self._ignore_markup()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._open_tag(tag, attrs, self_closing=True)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._open_tag(tag, attrs, self_closing=False)

    def _open_tag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
        *,
        self_closing: bool,
    ) -> None:
        if self._skip_depth > 0:
            if tag == "div" and not self_closing:
                self._skip_depth += 1
            return

        if tag == "a":
            if not self._stack and self._table_depth == 0:
                self._flush_text()
            return

        if self._table_depth > 0:
            self._open_table_tag(tag, attrs, self_closing=self_closing)
            return

        # Descendant <img> inside a top-level element is decomposed and its alt collected.
        if tag == "img" and self._stack:
            self._flush_text()
            self._record_img_alt(attrs)
            return

        # Unclosed <math> never occurs when a closing </math> exists (protected earlier).
        if tag == "math" and self._open_counts.get("math", 0) > 0:
            self._flush_text()
            self._pop_to("math")

        self._flush_text()

        # Top-level Blank-Page div skips its entire subtree.
        if not self._stack and tag == "div":
            label = _attr(attrs, "data-label") or ""
            if label == "Blank-Page":
                if not self_closing:
                    self._skip_depth = 1
                return
            self._top_label = label
            self._top_alts = []
        elif not self._stack:
            self._top_label = ""
            self._top_alts = []

        if tag == "table":
            frame = _Frame("table")
            self._stack.append(frame)
            self._open_counts["table"] = self._open_counts.get("table", 0) + 1
            open_str = f"<table{_format_table_attrs(attrs)}>"
            self._table_buf = [open_str]
            self._table_stack = ["table"]
            self._table_counts = {"table": 1}
            self._table_depth = 1
            if self_closing:
                self._table_buf.append("</table>")
                self._finish_table()
            return

        if tag == "source" and self._video_stack:
            src = _attr(attrs, "src")
            if src:
                vmeta = self._video_stack[-1].meta
                if isinstance(vmeta, list) and not vmeta[0]:
                    vmeta[0] = src

        meta: object = None
        if tag == "math":
            meta = _attr(attrs, "display")
        elif tag == "input":
            meta = _has_attr(attrs, "checked")
        elif tag == "ol":
            start_raw = _attr(attrs, "start")
            start = (
                int(start_raw)
                if start_raw and start_raw.isascii() and start_raw.isdigit()
                else 1
            )
            meta = [start, 0]
        elif tag == "img":
            meta = (
                _attr(attrs, "alt") or "",
                _attr(attrs, "src") or "",
                _attr(attrs, "title") or "",
            )
        elif tag == "video":
            meta = [_attr(attrs, "src") or "", _attr(attrs, "poster") or ""]
        elif tag == "tr":
            meta = [0, True]
        elif tag in ("td", "th"):
            cs = _attr(attrs, "colspan")
            colspan = (
                max(1, min(1000, int(cs)))
                if cs and cs.isascii() and cs.isdigit()
                else 1
            )
            meta = colspan
            if self._tr_stack:
                tmeta = self._tr_stack[-1].meta
                if isinstance(tmeta, list):
                    tmeta[0] += colspan
                    if tag == "td":
                        tmeta[1] = False

        frame = _Frame(tag, meta)
        self._stack.append(frame)
        self._open_counts[tag] = self._open_counts.get(tag, 0) + 1
        if tag == "pre":
            self._pre_depth += 1
        if tag in _PRE_WS_TAGS:
            self._pre_ws_depth += 1
        if tag in _NOFORMAT_TAGS:
            self._noformat_depth += 1
        if tag in ("td", "th") or _heading_level(tag) is not None:
            self._inline_depth += 1
        if tag == "li":
            self._li_depth += 1
        if tag == "video":
            self._video_stack.append(frame)
        elif tag == "tr":
            self._tr_stack.append(frame)

        if self_closing or tag in _EMPTY_ELEMENTS:
            self._pop_one()

    def _open_table_tag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
        *,
        self_closing: bool,
    ) -> None:
        if tag == "img":
            self._flush_text()
            self._record_img_alt(attrs)
            return

        if self._table_math_open:
            if tag != "math":
                return
            self._flush_text()
            self._finish_table_math()
        else:
            self._flush_text()

        if tag == "math":
            if self_closing:
                rendered = _format_math("", _attr(attrs, "display")).strip()
                if rendered:
                    self._table_buf.append(_escape_html(rendered))
                return
            self._table_math_open = True
            self._table_math_display = _attr(attrs, "display")
            self._table_math_buf = []
            return

        attr_str = _format_table_attrs(attrs)
        if tag in _EMPTY_ELEMENTS:
            self._table_buf.append(f"<{tag}{attr_str}/>")
            return

        if self_closing:
            self._table_buf.append(f"<{tag}{attr_str}></{tag}>")
            return

        self._table_buf.append(f"<{tag}{attr_str}>")
        self._table_stack.append(tag)
        self._table_counts[tag] = self._table_counts.get(tag, 0) + 1
        if tag == "table":
            self._table_depth += 1
        if tag in _PRE_WS_TAGS:
            self._pre_ws_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if self._skip_depth > 0:
            if tag == "div":
                self._skip_depth -= 1
            return

        if tag == "a":
            if not self._stack and self._table_depth == 0:
                self._flush_text()
            return

        if self._table_depth > 0:
            if (
                not self._table_math_open
                and self._table_stack
                and self._table_stack[-1] == tag
                and tag != "table"
                and tag not in _PRE_WS_TAGS
            ):
                if self._text_buf:
                    self._flush_text()
                self._table_stack.pop()
                self._table_buf.append(f"</{tag}>")
                self._table_counts[tag] -= 1
                return
            if self._table_math_open and tag == "math":
                self._flush_text()
                self._finish_table_math()
                return
            if self._table_counts.get(tag, 0) > 0:
                self._flush_text()
                if self._table_math_open:
                    self._finish_table_math()
                while self._table_stack:
                    popped = self._table_stack.pop()
                    self._table_buf.append(f"</{popped}>")
                    self._table_counts[popped] -= 1
                    if popped in _PRE_WS_TAGS:
                        self._pre_ws_depth -= 1
                    if popped == "table":
                        self._table_depth -= 1
                    if popped == tag:
                        break
                if self._table_depth == 0:
                    self._finish_table()
                return
            if self._open_counts.get(tag, 0) > 0:
                self._unwind_table()
                self._pop_to(tag)
            return

        if self._open_counts.get(tag, 0) > 0:
            self._flush_text()
            self._pop_to(tag)

    def close(self) -> None:
        super().close()
        if self._skip_depth > 0:
            self._skip_depth = 0
            self._text_buf.clear()
            return
        if self._table_depth > 0:
            self._unwind_table()
        self._flush_text()
        while self._stack:
            self._pop_one()

    def _pop_to(self, tag: str) -> None:
        while self._stack and self._open_counts.get(tag, 0) > 0:
            popped = self._pop_one()
            if popped == tag:
                break

    def _pop_one(self) -> str:
        frame = self._stack.pop()
        tag = frame.tag
        self._open_counts[tag] -= 1
        in_pre = self._pre_depth > 0
        if tag == "pre":
            self._pre_depth -= 1
        if tag in _PRE_WS_TAGS:
            self._pre_ws_depth -= 1
        if tag in _NOFORMAT_TAGS:
            self._noformat_depth -= 1
        heading_n = _heading_level(tag)
        if tag in ("td", "th") or heading_n is not None:
            self._inline_depth -= 1
        if tag == "li":
            self._li_depth -= 1
        if tag == "video":
            self._video_stack.pop()
        elif tag == "tr":
            self._tr_stack.pop()

        is_top = not self._stack
        is_passthrough = (
            not is_top and not in_pre and heading_n is None and tag not in _CONVERT_TAGS
        )
        children = frame.children
        parts = self._collect_parts(tag, children, in_pre)

        if is_passthrough:
            if not parts:
                payload: _Payload = ""
            elif len(parts) == 1:
                payload = parts[0]
            elif all(
                isinstance(p, list) or (p[0] != "\n" and p[-1] != "\n") for p in parts
            ):
                payload = list(parts)
            else:
                payload = _collapse_newlines([_flatten(p) for p in parts])
            self._deliver_closed(tag, payload, is_list=False)
            return tag

        flat_parts = [_flatten(p) for p in parts]
        text = "".join(flat_parts) if in_pre else _collapse_newlines(flat_parts)
        converted, is_list = self._convert_tag(tag, heading_n, frame.meta, text)
        self._deliver_closed(tag, converted, is_list=is_list)
        return tag

    def _collect_parts(
        self, tag: str, children: list[_Child], in_pre: bool
    ) -> list[_Payload]:
        if not children:
            return []
        rm_inside = _should_remove_inside(tag)
        n = len(children)
        parts: list[_Payload] = []
        for i, (kind, _, payload) in enumerate(children):
            if kind == _COMMENT:
                continue
            if kind == _TAG:
                if payload:
                    parts.append(payload)
                continue
            if kind == _LIST:
                assert isinstance(payload, str)
                before_para = False
                for j in range(i + 1, n):
                    nk, ntag, npayload = children[j]
                    if nk == _COMMENT:
                        continue
                    if nk == _TEXT:
                        if isinstance(npayload, str) and npayload.strip() != "":
                            before_para = True
                            break
                        continue
                    if ntag not in ("ul", "ol"):
                        before_para = True
                    break
                parts.append(payload + ("\n" if before_para else ""))
                continue

            # _TEXT child
            assert isinstance(payload, str)
            prev_outside = (
                i > 0
                and children[i - 1][0] in (_TAG, _LIST)
                and _should_remove_outside(children[i - 1][1])
            )
            next_outside = (
                i + 1 < n
                and children[i + 1][0] in (_TAG, _LIST)
                and _should_remove_outside(children[i + 1][1])
            )
            if payload.strip() == "" and (
                (rm_inside and (i == 0 or i == n - 1)) or prev_outside or next_outside
            ):
                continue
            if not in_pre:
                if "\n" in payload or "\r" in payload:
                    s = _RE_NEWLINE_WS.sub("\n", payload)
                else:
                    s = payload
                if "  " in s or "\t" in s:
                    s = _RE_WS.sub(" ", s)
            else:
                s = payload
            if prev_outside or (rm_inside and i == 0):
                s = s.lstrip(" \t\r\n")
            if next_outside or (rm_inside and i == n - 1):
                s = s.rstrip()
            if s:
                parts.append(s)
        return parts

    def _convert_tag(
        self, tag: str, heading_n: int | None, meta: object, text: str
    ) -> tuple[str, bool]:
        if tag == "p":
            stripped = text.strip(" \t\r\n")
            if self._inline_depth > 0:
                return f" {stripped} ", False
            return (f"\n\n{stripped}\n\n" if stripped else ""), False

        if tag in ("div", "article", "section", "dl"):
            stripped = text.strip()
            if self._inline_depth > 0:
                return f" {stripped} ", False
            return (f"\n\n{stripped}\n\n" if stripped else ""), False

        if tag == "math":
            display = meta if isinstance(meta, str) else None
            return _format_math(text, display), False

        if heading_n is not None:
            if self._inline_depth > 0:
                return text, False
            level = max(1, min(6, heading_n))
            cleaned = _RE_ALL_WS.sub(" ", text.strip())
            return f"\n\n{'#' * level} {cleaned}\n\n", False

        wrap = _INLINE_WRAP.get(tag)
        if wrap is not None:
            if self._noformat_depth > 0:
                return text, False
            prefix, suffix, core = _chomp(text)
            if not core:
                return "", False
            return f"{prefix}{wrap[0]}{core}{wrap[1]}{suffix}", False

        if tag in ("ul", "ol"):
            if self._li_depth > 0:
                return "\n" + text.rstrip(), False
            return "\n\n" + text, True

        if tag == "li":
            stripped = text.strip()
            if not stripped:
                return "\n", False
            parent = self._stack[-1] if self._stack else None
            if (
                parent is not None
                and parent.tag == "ol"
                and isinstance(parent.meta, list)
            ):
                bullet = f"{parent.meta[0] + parent.meta[1]}. "
                parent.meta[1] += 1
            else:
                bullet = "- "
            indent = " " * len(bullet)
            lines = stripped.split("\n")
            lines[0] = bullet + lines[0]
            for idx in range(1, len(lines)):
                if lines[idx]:
                    lines[idx] = indent + lines[idx]
            return "\n".join(lines) + "\n", False

        if tag == "blockquote":
            stripped = text.strip(" \t\r\n")
            if self._inline_depth > 0:
                return f" {stripped} ", False
            if not stripped:
                return "\n", False
            quoted = "\n".join(
                f"> {line}" if line else ">" for line in stripped.split("\n")
            )
            return f"\n{quoted}\n\n", False

        if tag == "br":
            if self._inline_depth > 0:
                return (text + " ") if text else " ", False
            return "  \n" + text, False

        if tag in ("code", "kbd", "samp"):
            if self._noformat_depth > 0:
                return text, False
            prefix, suffix, core = _chomp(text)
            if not core:
                return "", False
            max_ticks = max((len(m) for m in _RE_BACKTICKS.findall(core)), default=0)
            delim = "`" * (max_ticks + 1)
            if max_ticks > 0:
                core = f" {core} "
            return f"{prefix}{delim}{core}{delim}{suffix}", False

        if tag == "pre":
            if not text:
                return "", False
            cleaned = _RE_PRE_LSTRIP.sub("", text).rstrip(" \n")
            return f"\n\n```\n{cleaned}\n```\n\n", False

        if tag == "input":
            return ("☑" if meta else "☐"), False

        if tag == "hr":
            return "\n\n---\n\n", False

        if tag == "q":
            return f'"{text}"', False

        if tag in ("script", "style"):
            return "", False

        if tag == "dt":
            cleaned = _RE_ALL_WS.sub(" ", text.strip())
            if self._inline_depth > 0:
                return f" {cleaned} ", False
            if not cleaned:
                return "\n", False
            return f"\n\n{cleaned}\n", False

        if tag == "dd":
            stripped = text.strip()
            if self._inline_depth > 0:
                return f" {stripped} ", False
            if not stripped:
                return "\n", False
            lines = stripped.split("\n")
            lines[0] = ":   " + lines[0]
            for idx in range(1, len(lines)):
                if lines[idx]:
                    lines[idx] = "    " + lines[idx]
            return "\n".join(lines) + "\n", False

        if tag == "caption":
            return text.strip() + "\n\n", False

        if tag == "figcaption":
            return "\n\n" + text.strip() + "\n\n", False

        if tag == "img" and isinstance(meta, tuple):
            alt, src, title = meta
            if self._inline_depth > 0:
                return alt, False
            title_part = (
                f' "{title.replace(chr(34), chr(92) + chr(34))}"' if title else ""
            )
            return f"![{alt}]({src}{title_part})", False

        if tag == "video" and isinstance(meta, list):
            if self._inline_depth > 0:
                return text, False
            src, poster = meta
            if src and poster:
                return f"[![{text}]({poster})]({src})", False
            if src:
                return f"[{text}]({src})", False
            if poster:
                return f"![{text}]({poster})", False
            return text, False

        if tag in ("td", "th"):
            colspan = meta if isinstance(meta, int) else 1
            return " " + text.strip().replace("\n", " ") + " |" * colspan, False

        if tag == "tr" and isinstance(meta, list):
            full_colspan = int(meta[0])
            all_th = bool(meta[1])
            parent = self._stack[-1] if self._stack else None
            parent_tag = parent.tag if parent is not None else ""
            if parent is not None:
                is_first_row = not any(
                    k in (_TAG, _LIST) for k, _, _ in parent.children
                )
            else:
                is_first_row = not self._top_has_tag
            is_headrow = all_th or parent_tag == "thead"
            grandparent = self._stack[-2] if len(self._stack) >= 2 else None
            grandparent_has_thead = grandparent is not None and any(
                k == _TAG and ctag == "thead" for k, ctag, _ in grandparent.children
            )
            parent_has_prev_tag = (
                grandparent is not None
                and any(k in (_TAG, _LIST) for k, _, _ in grandparent.children)
                if parent_tag == "tbody"
                else False
            )
            is_head_row_missing = (is_first_row and parent_tag != "tbody") or (
                is_first_row and parent_tag == "tbody" and not grandparent_has_thead
            )
            overline = ""
            underline = ""
            if is_headrow and is_first_row:
                underline = "| " + " | ".join(["---"] * full_colspan) + " |\n"
            elif is_head_row_missing or (
                is_first_row
                and (
                    parent_tag == "table"
                    or (parent_tag == "tbody" and not parent_has_prev_tag)
                )
            ):
                overline = (
                    "| "
                    + " | ".join([""] * full_colspan)
                    + " |\n"
                    + "| "
                    + " | ".join(["---"] * full_colspan)
                    + " |\n"
                )
            return f"{overline}|{text}\n{underline}", False

        return text, False

    def _deliver_closed(self, tag: str, payload: _Payload, *, is_list: bool) -> None:
        if self._stack:
            self._stack[-1].children.append((_LIST if is_list else _TAG, tag, payload))
            return
        self._top_has_tag = True
        body = _flatten(payload).strip()
        if self._top_label in PICTURES:
            alt = "; ".join(self._top_alts)
            named = set(_WORD_RE.findall(alt.lower()))
            if named and len(named & set(_WORD_RE.findall(body.lower()))) >= 0.7 * len(
                named
            ):
                alt = ""
            note = "[Picture" + (f": {alt}" if alt else "") + "]"
            self.blocks.append(quote(note + (f"\n\n{body}" if body else "")))
        elif body:
            self.blocks.append(body)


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
    open_match = _MATH_START.search(layout)
    if open_match is None:
        return layout
    parts: list[str] = []
    pos = 0
    while open_match is not None:
        gt = layout.find(">", open_match.end())
        if gt == -1:
            break
        tag_end = gt + 1
        close_match = _MATH_CLOSE.search(layout, tag_end)
        if close_match is None:
            break
        parts.append(layout[pos:tag_end])
        body = layout[tag_end : close_match.start()]
        parts.append(body.replace("<", "&lt;") if "<" in body else body)
        parts.append(layout[close_match.start() : close_match.end()])
        pos = close_match.end()
        open_match = _MATH_START.search(layout, pos)
    if not parts:
        return layout
    parts.append(layout[pos:])
    return "".join(parts)


def markdown(layout: str) -> str:
    if not layout:
        return ""
    parser = _HTMLToMarkdown()
    parser.feed(_protect_math(layout))
    parser.close()
    return tidy("\n\n".join(parser.blocks))


def quote(text: str) -> str:
    return "\n".join(f"> {line}" if line else ">" for line in text.splitlines())


def tidy(text: str) -> str:
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return _MANY_NEWLINES.sub("\n\n", text).strip()
