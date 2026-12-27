---
name: transcribe
description: Transcribe PDFs, scanned images, audio, and video to searchable Markdown or JSONL with the `transcribe` CLI. Use whenever an agent needs text from PDFs, scans, screenshots, recordings, or lectures on wsl, pc, or mac, or needs help with transcribe flags, project rules, shared cache reuse, or exit codes.
---

# Transcribe

`transcribe` is installed on `PATH` on `wsl`, `pc`, and `mac`. It reads one PDF, image (JPEG, PNG, TIFF, or WebP), audio file, or video file and writes Markdown or JSONL to stdout. Progress lines and errors go to stderr.

Use `transcribe` directly whenever you need searchable text from a document or recording. You do not need to write custom OCR or Whisper scripts, pick a GPU backend, or check whether another agent already processed the same file.

## Common commands

```sh
transcribe book.pdf > book.md
transcribe --pages 1-5,12 book.pdf | rg 'theorem'
transcribe --jsonl --pages 2,4-6 book.pdf | jq .
transcribe --lang es lecture.mp4 > lecture.txt
transcribe --jsonl - < scan.png
transcribe --version
```

Page numbers start at 1 and ranges include both ends. Pages print once in ascending source order, including headings for blank pages. Audio and video transcription handles English and Spanish, keeps the recording timestamps, and reads the default audio track. Pass `--lang es` or `--lang en` when a short clip or an accent throws off automatic language detection. Changing `--lang` runs a separate pass and stores a separate cache entry.

A run can write a valid prefix to stdout before failing on a later page. When updating an existing output file, write to a temporary file in the same directory and rename it after exit 0.

```sh
tmp=$(mktemp ./notes.md.XXXXXX) || exit 1
if transcribe notes.pdf > "$tmp"; then
    mv "$tmp" notes.md
else
    status=$?
    rm -f "$tmp"
    exit "$status"
fi
```

## Shared cache and timing

The client needs temporary disk space for a copy of the input. On an audio or video cache miss, it also stores up to 1 GiB of FLAC audio until the transfer finishes.

`transcribe` dispatches work through `~/.local/bin/transcribe-host` on WSL (`wsl.exe` from `pc`, `ssh -T` from `mac`) and stores raw results in `~/.cache/transcribe` on WSL.

Speech requires a FLAC-capable client, WSL helper, and worker. The client sends lossless 16 kHz mono 16-bit FLAC. Both the upload and decoded audio must fit in 1 GiB, about 9 hours. Speech cache entries from the raw PCM version no longer match, so the next run needs credit.

The cache is keyed by file bytes, page number, language, model revision, inference settings, and the workspaces allowed for that folder. Renaming or copying a file reuses the cached result. Requesting `--jsonl` after Markdown, or requesting a subset or superset of pages, skips GPU work for pages already stored. If two agents request overlapping pages at the same time, the second waits on the file lock and receives the first agent's result once the first run finishes.

A full cache hit needs WSL access and makes zero calls to Modal. If the helper cannot look up a worker within 90 seconds, it returns exit 75 before submitting that work. Cold GPU starts on a cache miss take about 5 to 6 minutes for OCR (vLLM loading Chandra weights on an L4) and about 1 minute for audio and video (WhisperX large-v3 on an L4). Once a worker is warm, pages run concurrently and finish much faster, so give cold commands a generous timeout and do not kill and retry them after a minute.

## Safety, project rules, and billing

Two Modal workspaces are configured on WSL, each with a `$0` monthly out-of-pocket spend limit and a `$30` monthly Starter credit grant. Before submitting new work, `transcribe-host` checks workspace identity, remaining credit, and that the `$0` spend limit was verified within the past 30 days. It stops if any billed amount appears.

For everyday work, only run `transcribe` on files or stdin. Do not edit `~/.config/transcribe/config.toml` or `~/.modal.toml`, and do not deploy Modal workers unless the user asks.

`[[rule]]` entries in `~/.config/transcribe/config.toml` can restrict which workspaces a folder is allowed to use (or set `allow = []` to block automatic runs in that folder). `transcribe` intersects the rules for the input path, its resolved symlink path, and the current working directory. Stdin (`-`) has no input path, so when piping a file from a restricted project, run `transcribe` from inside that project directory.

Never delete `.lock` files under `~/.cache/transcribe`. If a submission fails with an uncertain outcome, `transcribe-host` leaves a pending marker in `~/.cache/transcribe` without a Modal call ID and will not resubmit that cache key automatically, to prevent duplicate GPU runs. Do not delete that pending file. Report the cache key and workspace printed on stderr to the user.

## Exit codes

- `0` means that the full output was written to stdout.
- `1` means that processing failed or a submission outcome was uncertain. Read stderr. If stderr shows a saved Modal call ID, rerunning the exact command fetches the finished result without submitting a second job.
- `2` means invalid flags, a missing file, unsupported media, or empty input. Fix the command or input.
- `75` means that WSL, Modal capacity, network access, or Starter credit is temporarily unavailable. Check WSL reachability or retry later.
- `77` means that authorization, project rules, workspace identity, or an expired 30-day check on the `$0` spend limit blocked the run. Check the `[[rule]]` entries in `~/.config/transcribe/config.toml` or ask the user to re-verify the `$0` spend limit.
