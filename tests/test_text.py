"""Every word that the model wrote is in the Markdown, once and in order.

TRANSCRIBE_PAGES can name a folder with more pages, such as the thousands of real ones."""

import html
import json
import os
import re
from pathlib import Path

import pytest

from transcribe import text

PAGES = Path(os.environ.get("TRANSCRIBE_PAGES", Path(__file__).parent / "pages"))
PARTS = 16
# What a table, a superscript or a picture leaves in the Markdown, which is not a word.
MARKUP = re.compile(r'</?[a-z]\w*( \w+="\d+")*/?>|\[Picture: ')
# What only the Markdown has: the label of an item.
ADDED = re.compile(r"\d{0,3}[a-z]{0,2}|[ivxl]+", re.IGNORECASE)


def written(page: str) -> str:
    page = re.sub(r'<img[^>]*?alt="([^"]*)"[^>]*>', r" \1 ", page)
    page = re.sub(r'<input type="text" value="([^"]*)"[^>]*>', r" \1 ", page)
    return html.unescape(re.sub(r"</?[a-zA-Z][^>]*>", " ", page))


@pytest.mark.parametrize("part", range(PARTS))
def test_every_word(part):
    files = sorted(PAGES.rglob("*.html"))
    assert files
    for file in files[part::PARTS]:
        page = file.read_text()
        letters = re.sub(r"\W", "", MARKUP.sub("", html.unescape(text.markdown(page))))
        place = 0
        for word in re.findall(r"\w+", MARKUP.sub("", written(page))):
            found = letters.find(word, place)
            assert found >= 0, (file, word)
            assert ADDED.fullmatch(letters, place, found), (file, word)
            place = found + len(word)
        assert ADDED.fullmatch(letters, place), file


def test_looks():
    """What agents read and search for, on two pages with a little of everything."""
    pages = Path(__file__).parent / "pages"
    exercises = text.markdown((pages / "exercises.html").read_text())
    for line in [
        "## Exercises & problems",
        "- 8. Prove or disprove:",
        "  - a. the series converges;",
        "  - b. it converges **absolutely**, with x<sup>2</sup> and H<sub>2</sub>O.",
        "- iv. fourth",
        "2. two",
        "- point",
        "3. (a)",
        "1. 1.30 m",
        "2. (a) 9 V (b) 12 V",
        "- (c) right",
        "Text outside of every block",
    ]:
        assert line in exercises.splitlines()
    assert (
        "- 7. Let $0 < r < 1$ and $f(z) = \\sum_{n=0}^{\\infty} a_n z^n$." in exercises
    )
    table = text.markdown((pages / "table.html").read_text())
    for piece in [
        '<th colspan="2">Item</th><th>Paid</th>',
        '<td rowspan="2">Rent</td><td>$\\pi \\leq 4$</td><td>☑</td>',
        "<td>a | b</td><td>☐</td>",
        "Name: Ada Lovelace ☑ yes ☐ no",
        "[Picture: A graph of y = x^2, where a < b]",
        'if (a < b) {\n    printf("%d_%s\\n", *x, y);\n\n}',
        "See http://example.org/a_b, 5 * 3 * 2 and snake_case_name.",
    ]:
        assert piece in table


def test_formats():
    page = {"html": "<p>año</p>"}
    assert text.document(page, 7, jsonl=False) == "## Page 7\n\naño\n\n"
    assert json.loads(text.document(page, 7, jsonl=True)) == page | {
        "page": 7,
        "text": "año",
    }
    assert text.document({"html": ""}, 7, jsonl=False) == "## Page 7\n\n"
    assert text.document(page, None, jsonl=False) == "año\n\n"
    said = {"sentences": [{"start": 3725.9, "end": 3730, "text": " Qué tal. "}]}
    assert text.speech(said, jsonl=False) == "[01:02:05] Qué tal.\n"
    assert json.loads(text.speech(said, jsonl=True)) == said["sentences"][0]
