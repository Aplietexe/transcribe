# Requirements

Transcribe turns a single PDF, image, audio recording, or video into searchable Markdown or JSONL on stdout for the owner and the owner's agents, using free Modal GPU credit.

Everything the program must satisfy belongs in this file. Contributors and tests should rely only on behavior stated here.

## Core requirements

1. Handle any file size, duration, or page count that the underlying tools and Modal workers can process.
2. For a PDF, output one `## Page N` heading and the text of each requested page once, in ascending order, including blank pages. For an image, output its text. Render pages and photos upright and sharp enough for small print.
3. For audio or video, transcribe the speech of the default track in English or Spanish with recording timestamps. Silence produces empty output.
4. Keep headings, lists, tables, formulas, and checked or unchecked boxes in Markdown without dropping text the model read. With `--jsonl`, output the same text along with page numbers or timestamps and the raw model output.
5. Exit 0 only when every requested page or recording finishes completely. Cut-off output, endless model repetition, or a reply from workers with different settings is an error. Any output written to stdout before an error must be accurate for the pages or segments already emitted.
6. Reuse previously recognized results regardless of filename, requested page subset, or output format. Concurrent commands asking for the same unit share one Modal run.
7. If a command is killed while work is running at Modal, the next command picks up the in-flight call instead of starting a new one.
8. Send work only to a Modal workspace listed in the config that still has free monthly credit and shows no billed charges.
9. Run the same CLI command on Linux, Windows, and macOS, sharing cached text through one Linux host helper.
10. Return exit code 0 when complete, 1 on failure, 2 on bad input or options, 75 when the host helper, Modal, or free credit is temporarily unavailable, and 77 when an account or workspace is disallowed or shows a charge. Write only the transcript to stdout and diagnostics to stderr.

## Interface

- Command `transcribe [--pages SPEC] [--lang {en,es}] [--jsonl] FILE` (use `-` for stdin). `--pages` accepts comma-separated 1-based page numbers and inclusive ranges such as `2,5-8` and is valid only for PDFs. `--lang` forces `en` or `es` and is valid only for recordings.
- Supported inputs are PDFs, single-frame images (AVIF, BMP, GIF, HEIF, JPEG, JPEG2000, PNG, PPM, TIFF, WEBP, plus multi-preview phone MPO photos), and audio or video formats FFmpeg can decode.
- Markdown output uses `## Page N` headings for PDF pages, plain Markdown for images, and `[HH:MM:SS] <sentence>` lines for recordings.
- JSONL output (`--jsonl`) writes one JSON object per line. PDFs write `{"page": N, "text": "...", "html": "..."}`, images write `{"text": "...", "html": "..."}`, and recordings write one WhisperX aligned sentence object per line (`start`, `end`, `text`, and word timestamps).
- Config and cache live on the host machine at `~/.config/transcribe/config.toml` (ordered `[[workspace]]` entries with `name` and `profile`), `~/.modal.toml` (Modal credentials by profile), and `~/.cache/transcribe/<RECOGNIZER>/<sha256>/` (`about.json`, per-unit `.json` results, and `.call` files locked with `flock` for in-flight calls).

## Optimization directions

These directions are ordered so earlier ones take priority when two conflict. Unlike the requirements above, they are not pass-or-fail rules. Use them to weigh implementation trade-offs and proposals to change requirements or assumptions.

1. Keep end-to-end latency and Modal round trips low, including skipping file upload when cached results already exist and keeping the GPU worker fed with batched pages.
2. Keep free Modal credit usage low by sharing cached results and in-flight calls across agents and machines.
3. Keep the Windows and macOS clients simple and dependency-free.

## Out of scope

We do not write code or tests for anything listed below.

- Strict exactly-once execution across failures. Normal repeat calls, concurrent commands, and restarts after a killed command reuse cached or in-flight work, but after an error or a lost Modal reply the next command may run a unit again.
- Speaker diarization, subtitles, translation, and languages other than English and Spanish.
- Multi-frame images other than phone MPO previews, and unusual pixel formats (`I*` and `F*` modes).
- Reading cache files saved by older `RECOGNIZER` versions or maintaining compatibility across mismatched client, helper, and worker versions.
