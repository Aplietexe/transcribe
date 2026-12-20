"""Make the synthetic four-page test and two spoken references on macOS."""

import argparse
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    pages = []
    for n, label in enumerate(("ALPHA", "BRAVO", "CHARLIE", "DELTA"), 1):
        im = Image.new("RGB", (850, 1100), "white")
        draw = ImageDraw.Draw(im)
        for y, size, text in [
            (80, 52, f"{label}  Page {n}"),
            (200, 35, "The book is on the table."),
            (320, 40, "x + 3 = 10"),
        ]:
            draw.text(
                (60, y),
                text,
                font=ImageFont.truetype(
                    "/System/Library/Fonts/Supplemental/Arial.ttf", size
                ),
                fill="black",
            )
        pages.append(im)
    pages[0].save(
        args.directory / "book.pdf",
        resolution=150,
        save_all=True,
        append_images=pages[1:],
    )
    pages[3].save(args.directory / "image.png")
    samples = {
        "es": (
            "Mónica",
            "Buenos días. Vamos a abrir el libro en la página número siete. La clase de matemáticas comienza a las nueve de la mañana. Mañana vamos a estudiar la historia de la ciudad.",
        ),
        "en": (
            "Samantha",
            "Please open the blue notebook on page seventeen. Today we will study the motion of a falling object. The temperature is twenty degrees. The next lecture starts on Friday morning.",
        ),
    }
    installed = subprocess.check_output(["say", "-v", "?"], text=True)
    for language, (voice, _) in samples.items():
        if not any(
            line.split()[:1] == [voice]
            and any(
                word.startswith(language + "_")
                for word in line.partition("#")[0].split()
            )
            for line in installed.splitlines()
        ):
            raise SystemExit(f"missing {language} voice {voice}")
    with tempfile.TemporaryDirectory() as tmp:
        for lang, (voice, words) in samples.items():
            source = Path(tmp) / (lang + ".aiff")
            subprocess.run(["say", "-v", voice, "-o", source, words], check=True)
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-i",
                    source,
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    args.directory / (lang + ".wav"),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
