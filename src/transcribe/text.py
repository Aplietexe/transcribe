"""What the models wrote, as Markdown or JSON lines."""

import json
import re

from bs4 import BeautifulSoup
from markdownify import MarkdownConverter


class Converter(MarkdownConverter):
    def convert_table(self, el, text, parent_tags):
        # Markdown tables cannot hold cells that span rows or columns.
        return f"\n\n{el}\n\n"


CONVERTER = Converter(
    heading_style="ATX",
    bullets="-",
    escape_misc=False,
    escape_underscores=False,
    escape_asterisks=False,
    sub_symbol="<sub>",
    sup_symbol="<sup>",
    strip=["a"],
)


# Such as 5. or 2.1) or (b) or [iv], which the model often writes into the item itself.
OWN_LABEL = re.compile(r"[(\[]?(\d+(?:\.\d+)*|[a-z]|[ivx]+)[.)\]]\s+\S", re.IGNORECASE)


def markdown(html: str) -> str:
    page = BeautifulSoup(html, "html.parser")
    for formula in page("math"):
        sign = "$$" if formula.get("display") == "block" else "$"
        formula.replace_with(f"{sign}{formula.get_text().strip()}{sign}")
    for box in page("input"):
        filled = box.get("value", "") if box.get("type") == "text" else "☐"
        box.replace_with("☑" if box.has_attr("checked") else str(filled))
    for picture in page("img"):
        picture.replace_with(f"[Picture: {picture.get('alt', '')}]")
    for numbered in page("ol"):
        items = numbered("li", recursive=False)
        hidden = "list-style-type: none" in str(numbered.get("style"))
        label = LABELS.get(numbered.get("type"))
        if hidden or labelled([item.get_text().strip() for item in items]):
            numbered.name = "ul"
        elif label:
            for number, item in enumerate(items, 1):
                item.insert(0, f"{label(number)}. ")
            numbered.name = "ul"
    for table in page("table"):
        for tag in (table, *table(True)):
            tag.attrs = {k: v for k, v in tag.attrs.items() if k.endswith("span")}
    return re.sub(r"\n{3,}", "\n\n", CONVERTER.convert_soup(page)).strip()


def letters(number: int) -> str:
    before, last = divmod(number - 1, 26)
    return (letters(before) if before else "") + chr(ord("a") + last)


def roman(number: int) -> str:
    text = ""
    for value, sign in (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"):
        text += sign * (number // value)
        number %= value
    return text


def labelled(items: list[str]) -> bool:
    """Whether items have labels of their own. Those rise, unlike answers: (d), (a), (a)."""
    matches = [OWN_LABEL.match(item) for item in items]
    labels = [match[1].lower() for match in matches if match]
    if len(labels) < len(items):
        return False
    for kind in (letters, roman):
        order = {kind(number): number for number in range(1, 40)}
        places = [order.get(label, 0) for label in labels]
        if all(places) and places == sorted(set(places)):
            return True
    return all(label[0].isdigit() for label in labels)


LABELS = {
    "a": letters,
    "A": lambda number: letters(number).upper(),
    "i": roman,
    "I": lambda number: roman(number).upper(),
}


def document(reply: dict, page: int | None, jsonl: bool) -> str:
    text = markdown(reply["html"])
    if jsonl:
        place = {} if page is None else {"page": page}
        record = place | {"text": text, "html": reply["html"]}
        return json.dumps(record, ensure_ascii=False) + "\n"
    heading = "" if page is None else f"## Page {page}\n\n"
    return heading + (f"{text}\n\n" if text else "")


def speech(reply: dict, jsonl: bool) -> str:
    lines = []
    for sentence in reply["sentences"]:
        if jsonl:
            lines.append(json.dumps(sentence, ensure_ascii=False))
        else:
            minutes, seconds = divmod(int(sentence["start"]), 60)
            hours, minutes = divmod(minutes, 60)
            lines.append(
                f"[{hours:02}:{minutes:02}:{seconds:02}] {sentence['text'].strip()}"
            )
    return "".join(f"{line}\n" for line in lines)
