---
name: transcribe
description: Transcribe a PDF, image, audio, or video file to searchable Markdown or JSONL with the `transcribe` CLI. Use whenever an agent needs text from scans, documents, screenshots, lectures, or recordings, or needs help with `transcribe` flags, output formats, caching, or exit codes.
---

# Transcribe

`transcribe` reads a single PDF, image, audio, or video file and writes Markdown or JSONL to stdout, with diagnostics on stderr. It runs on Linux, Windows, and macOS through a shared host helper on Linux and GPU workers on Modal backed by free monthly credit.

```sh
transcribe book.pdf > book.md
transcribe --pages 1-5,12 book.pdf > excerpt.md
transcribe --jsonl book.pdf > book.jsonl
transcribe --lang es lecture.mp4 > lecture.md
transcribe scan.png > scan.md
```

## Running it

- Redirect stdout to a file and check the exit code before reading the file, because piping into `rg` or `jq` hides `transcribe`'s exit code. Any output written before an error is accurate. A retry reuses cached pages and writes the full transcript again, so overwrite with `>`.
- Cold starts and large files can take several minutes, so use a multi-minute timeout or run in the background and wait for completion. Invoking an interrupted command again attaches to the Modal job already in progress.
- Results are cached across machines by content hash and reused across filenames, page subsets, and output formats. For audio or video, autodetection, `--lang en`, and `--lang es` are cached separately. When every requested result is cached, `transcribe` skips uploading the file.
- Parallel commands requesting the same work share one Modal job, provided audio or video commands use the same `--lang`.

## Options and output

- Pass one file path, or `-` to read from stdin. Supported inputs are PDFs, single-frame images, and audio or video formats FFmpeg can decode.
- For PDFs, `transcribe` writes each requested page once in ascending order under a `## Page N` heading, including blank pages. Pass `--pages SPEC` with comma-separated 1-based page numbers and inclusive ranges such as `2,5-8`. That flag works only on PDFs.
- For images, `transcribe` writes Markdown without a page heading.
- For audio or video, `transcribe` writes English or Spanish speech from the default audio track as `[HH:MM:SS] <sentence>` lines, or empty output for silence. Other languages are unsupported. Pass `--lang en` or `--lang es` if autodetection picks the wrong language for a short clip or strong accent. That flag works only on audio or video.
- Pass `--jsonl` for one JSON object per line. For PDFs each object has `page`, `text`, and raw model `html`. For images it has `text` and `html`. For audio or video each object is an aligned sentence with `start` and `end` in seconds, `text`, and a `words` list of word timestamps.

## Exit codes

| Exit | Meaning | Action |
| --- | --- | --- |
| `0` | Complete | Use stdout |
| `1` | Recognition or runtime failure | Read stderr. If autodetection rejected an English or Spanish file, rerun with `--lang`. Otherwise retry once |
| `2` | Missing file, invalid input, or bad options | Fix the command or input file |
| `75` | Host helper, Modal, or free monthly credit unavailable | Read stderr. Retry later for a transient outage, or stop and tell the owner if monthly credit is exhausted |
| `77` | Modal account or workspace disallowed or showing a billed charge | Read stderr and ask the owner to check the Modal account |
