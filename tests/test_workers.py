"""What the workers do when a model goes on without end, in every way that can happen."""

import asyncio
import itertools
from types import SimpleNamespace

import pytest

from workers.app import Ending
from workers.ocr.engine.reader import whole

# How a try of a page can end, and what vLLM calls it.
ENDS = {"cut off": "length", "loop": "repetition", "text": "stop", "dots": "stop"}


@pytest.mark.parametrize("tries", range(1, 6))
def test_page(tries):
    for story in itertools.product(ENDS, repeat=tries):
        written = [
            SimpleNamespace(finish_reason=ENDS[end], text=f"{end} {n}")
            for n, end in enumerate(story)
        ]
        left = dict(enumerate(written))

        async def generate(attempt: int, story=story, left=left):
            assert "text" not in story[:attempt]  # Nobody waits for more.
            return left.pop(attempt)  # Nor asks for the same try twice.

        read = asyncio.run(whole(generate, lambda text: "dots" in text, tries))
        complete = [one.text for one in written if one.finish_reason == "stop"][:2]
        # Dots come out only when no try until then gave a text without them.
        better = [text for text in complete if "text" in text]
        assert read in (better or complete or [None])


def test_speech():
    """Three pieces of sound. A piece is endless when it has half of the largest length."""
    for first in itertools.product([5, 223, 224], repeat=3):
        for second in itertools.product([7, 224], repeat=3):
            asked = []

            def generate(
                sound, prompts, asked=asked, first=first, second=second, **how
            ):
                # Whisper says the same again, unless it may not repeat itself.
                asked.append(how)
                lengths = second if how.get("no_repeat_ngram_size") else first
                return [SimpleNamespace(sequences_ids=[[0] * n]) for n in lengths]

            whisper = Ending(SimpleNamespace(generate=generate))
            expected = [a if a < 224 else b for a, b in zip(first, second, strict=True)]
            if 224 in expected:
                with pytest.raises(RuntimeError, match="without end"):
                    whisper.generate(None, [], max_length=448)
            else:
                said = whisper.generate(None, [], max_length=448)
                assert [len(piece.sequences_ids[0]) for piece in said] == expected
            assert len(asked) == (2 if 224 in first else 1)
