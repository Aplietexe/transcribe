# Media and rendering

Local preprocessing extracts normalized PNG pages via PDFium/Pillow and 16 kHz mono PCM16 audio via FFmpeg/FFprobe (preserving container start offsets and selecting the default audio track), and converts Chandra layout HTML into searchable Markdown and JSONL without losing math or tables.

## Sub-features

- `media-sniffing-and-images` checks image headers before `%PDF-` sniffing, clamps thumbnail dimensions to `>= 1`, handles EXIF orientation and 32-bit float TIFFs, and rejects animated/corrupt/oversized inputs with exit `2`.
- `audio-video-extraction` probes container/stream start offsets (handling `"N/A"` -> `None`), skips `attached_pic` album-art video streams, selects the default audio track, and enforces the 1 GiB PCM transfer cap.
- `chandra-markdown-rendering` iterates all top-level `soup.contents` (preserving bare sibling tags), protects raw `<` inside `<math>` without global `html.unescape`, converts `<math>` inside `<table>` cells, suppresses `Blank-Page` and white-page picture hallucinations, and preserves LaTeX word boundaries.

## How to get to it (user POV)

- Pass any PDF, JPEG, PNG, TIFF, WebP, WAV, MP3, FLAC, MP4, or MKV file (or stdin `-`) to `transcribe` with or without `--jsonl`, `--pages`, or `--lang`.

## Driving it with verify-transcribe

Preconditions:

- `ffmpeg` and `ffprobe` are installed on `PATH` (`verify.sh --doctor` passes).

- **Run full media-and-rendering feature suite.** Execute `bash .agents/skills/verify-transcribe/scripts/verify.sh --feature media-and-rendering`. Runs `test_render.py` (including Hypothesis block-marker and offset properties), `test_media.py` (real PDFium, Pillow, FFmpeg, FFprobe), and `test_quality_replay.py` with `skipped == 0`.
- **Verify delayed-audio timestamp shift.** Confirm `test_media.py` and `test_render.py` verify that a delayed MKV audio stream shifts both segment and word timestamps by `request.offset`.
- **Verify D1/D2 HTML math and sibling fixes.** Confirm `test_render.py` and `test_quality_replay.py` verify raw `<` inside `<math>a < b</math>`, bare sibling `<p>` elements, `<math>` inside `<table>`, and HTML entities inside `<code>`.

## Gotchas

- `render.markdown()` preserves full LaTeX (`$...$` / `$$...$$`) when non-`SYMBOLS` commands remain, and simplifies simple expressions like `0 \leq n \leq 10` to `0 ≤ n ≤ 10`.
- `media.py` runs `ffmpeg`/`ffprobe` with `-nostdin` so subprocesses never steal piped stdin from `transcribe -`.
