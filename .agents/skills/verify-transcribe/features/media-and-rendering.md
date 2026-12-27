# Media and rendering

The client prepares PNG pages and lossless 16 kHz, 16-bit mono FLAC audio. It preserves the default audio track's offset and renders Chandra HTML as Markdown or JSONL.

## Sub-features

- `media-sniffing-and-images` checks image headers before `%PDF-` sniffing, clamps thumbnail dimensions to `>= 1`, handles EXIF orientation and 32-bit float TIFFs, and rejects animated/corrupt/oversized inputs with exit `2`.
- `audio-video-extraction` checks stream and container offsets, skips attached cover art, and selects the default audio track. The FLAC upload and the decoded PCM each have a 1 GiB limit.
- `chandra-markdown-rendering` iterates all top-level `soup.contents` (preserving bare sibling tags), protects raw `<` inside `<math>` without global `html.unescape`, converts `<math>` inside `<table>` cells, suppresses `Blank-Page` and white-page picture hallucinations, and preserves LaTeX word boundaries.

## How to get to it (user POV)

- Pass any PDF, JPEG, PNG, TIFF, WebP, WAV, MP3, FLAC, MP4, or MKV file (or stdin `-`) to `transcribe` with or without `--jsonl`, `--pages`, or `--lang`.

## Driving it with verify-transcribe

Preconditions:

- `ffmpeg` and `ffprobe` are installed on `PATH` (`verify.sh --doctor` passes).

- **Run full media-and-rendering feature suite.** Execute `scripts/vm --feature media-and-rendering`. Runs `test_render.py` (including Hypothesis block-marker and offset properties), `test_media.py` (real PDFium, Pillow, FFmpeg, FFprobe), and `test_quality_replay.py` with `skipped == 0`.
- **Check audio.** Find both cases of `test_audio_track_selection_and_offset` in `junit.xml`. `delayed-video-second-default` checks that the client selects the second track with a two-second offset. `audio-only-no-default` checks that it selects the first track with zero offset. Also find `test_speech_flac_is_lossless_smaller_and_strips_metadata` for FLAC extraction and `test_speech_records_shift_segments_and_words_by_the_offset` for segment and word timestamps.
- **Check HTML rendering.** Confirm the render and replay cases cover raw `<` in math, bare sibling paragraphs, table math and HTML entities.

## Gotchas

- `render.markdown()` preserves full LaTeX (`$...$` / `$$...$$`) when non-`SYMBOLS` commands remain, and simplifies simple expressions like `0 \leq n \leq 10` to `0 ≤ n ≤ 10`.
- FFprobe and the FFmpeg decoder read stdin from `DEVNULL`. The FLAC encoder reads the decoder's pipe. Only FFmpeg receives `-nostdin`.
