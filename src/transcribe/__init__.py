"""What the command, the helper and the workers share."""

import sys
from collections.abc import Callable

# Names the workers at Modal and the folder with their saved text. Raise the number when a
# change to the workers, or to the pictures and sound they get, can change the text.
RECOGNIZER = "transcribe-4"
OCR_CONCURRENCY = 144  # Pages at one worker. It reads 128, and the rest get ready.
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
