"""What the command, the helper and the workers share."""

import sys
from collections.abc import Callable

# Names the workers at Modal and the folder with their saved text. Raise the number when a
# change to the workers, or to the pictures and sound they get, can change the text.
RECOGNIZER = "transcribe-2"
# Per-container OCR concurrency. Jobs up to 128 pages stay on one saturated container.
AT_ONCE = 128
# Maximum OCR containers at Modal so larger books scale out across up to 4 containers.
OCR_CONTAINERS = 4
# The first thing that the helper writes. When WSL fails, wsl.exe writes why to stdout.
GREETING = b"transcribe\n"


class Failure(Exception):
    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


def exit_code(run: Callable[[], int]) -> int:
    """Run a command. Python itself ends every other error with exit 1 and a message."""
    try:
        return run()
    except Failure as failure:
        print(f"transcribe: {failure}", file=sys.stderr)
        return failure.code
