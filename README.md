# transcribe

Write searchable Markdown or JSONL from one PDF, image, audio file, or video.

```sh
transcribe book.pdf > book.md
transcribe --pages 2,5-8 book.pdf | rg 'teorema'
transcribe --lang es lecture.mp4
transcribe --jsonl - < scan.png | jq .
```

Page numbers start at one. Ranges include both ends. The command emits each selected page once in source order, including blank headings. Speech accepts English and Spanish. It keeps the recording clock and sends only the default audio track. If a short clip or an unusual accent confuses automatic language detection, supply `--lang es` or `--lang en`. Changing the language runs a separate recognition pass. Progress and errors go to stderr.

A command can write a valid prefix before failing. To replace an existing transcript safely, write to a temporary file in the destination directory and rename it on success.

```sh
tmp=$(mktemp ./notes.md.XXXXXX) || exit 1
if transcribe notes.pdf > "$tmp"; then
    mv "$tmp" notes.md
else
    status=$?
    rm "$tmp"
    exit "$status"
fi
```

## Install

Use Python 3.12 and uv. Put FFmpeg and FFprobe on the path for audio and video. Supported images are single-frame JPEG, PNG, TIFF, and WebP. The renderer targets 300 dpi and scales down pages larger than about 33.6 million pixels. Speech uses lossless FLAC with one 16-bit channel at 16 kHz. Both the upload and the decoded PCM must fit in 1 GiB, about 9 hours of audio. Allow temporary disk space for a copy of the input and up to 1 GiB of FLAC audio on a cache miss.

1. In the checkout on WSL, run `uv sync --locked --extra host` and `uv build --wheel`. Export the exact dependency versions with `uv export --locked --no-dev --extra host --no-emit-project --no-hashes -o constraints.txt`.
2. Install the WSL helper with `uv tool install --python 3.12 -c constraints.txt --with modal==1.7.1 dist/transcribe_filter-0.1.4-py3-none-any.whl`. Keep the installed `transcribe-host` at `~/.local/bin/transcribe-host`.
3. Copy the wheel and constraints to Windows and macOS. Run `uv tool install --python 3.12 -c constraints.txt transcribe_filter-0.1.4-py3-none-any.whl`.
4. On macOS, verify that `ssh -T -o BatchMode=yes wsl 'test -x ~/.local/bin/transcribe-host'` succeeds. On Windows, verify `wsl.exe --distribution Ubuntu --cd "~" --exec /usr/bin/test -x .local/bin/transcribe-host` in PowerShell. Windows calls the Ubuntu distribution directly because Windows OpenSSH can stall on interactive binary pipes. Set `wsl_distribution` in the Windows client config if the helper lives in a differently named distribution.
5. Configure the host and each client, then deploy the workers as described below. A cache hit requires the WSL helper but no provider connection.

For speech, use a client, WSL helper, and worker that all support FLAC. The helper rejects replies from older workers. The format change gives speech a new cache key, so the first run on a recording needs credit even if you transcribed it before. PDF and image cache keys stay the same.

## Enroll a workspace

Check the Starter grant and the **monthly net spend limit** on the Modal billing dashboard. The limit must be $0. A usage limit is a different setting. Verify the profile name and workspace identity. The SDK cannot check the dashboard limit. The host refuses new work when the recorded verification is more than 30 days old. Recheck after any change to the plan or limits.

Put the following in `~/.config/transcribe/config.toml` on WSL. Replace the sample names and date. Keep tokens in the Modal SDK's own configuration. Repeat the workspace table for each allowed account in preference order.

```toml
[[workspace]]
profile = "my-profile"
name = "my-workspace"
verified_on = 2026-12-20
grant = 30
spend_limit = 0
```

Use `uv run --locked --extra host python scripts/deploy.py my-profile --check` to check identity and credit. Remove `--check` to deploy the two L4 workers. Deployments and tests consume resources. Each class scales down to zero. The model weights load offline. The worker needs network access to retrieve inputs from Modal's temporary blob storage. This command never edits billing settings. Other applications share each account's limit. Usage estimates can lag, and storage can continue to accrue.

Both workers use [Modal GPU memory snapshots](https://modal.com/docs/guide/memory-snapshots), an alpha feature. The first calls after a deploy can still take several minutes while Modal captures the loaded models. Check the startup log for each container. A full start logs `loaded` followed by `ready`. A restored worker logs only `ready`.

The Spanish aligner uses [VoxPopuli Spanish weights distributed by torchaudio under CC BY-NC 4.0](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.VOXPOPULI_ASR_BASE_10K_ES.html).

## Restrict a project

Windows and macOS require a client policy at `~/.config/transcribe/config.toml`. Use `host = "wsl"` there and add rules on each calling machine. Use an absolute path or one beginning with `~`. The source path, resolved path, and working directory can each restrict the allowed workspaces. Their intersection applies. Use an empty list for manual-only work. A pipe carries no source path. Run it in the restricted directory and check the project's rules before sending any material.

```toml
[[rule]]
path = "~/private-course"
allow = ["my-workspace"]

[[rule]]
path = "~/manual"
allow = []
```

## Cache and recovery

WSL keeps raw transcripts under `~/.cache/transcribe`. Treat them as private. The config and cache respect `XDG_CONFIG_HOME` and `XDG_CACHE_HOME`. There is no automatic eviction. Identical bytes share work within the same processing scope and recognition settings. Changing any PDF byte invalidates the entire document. Renaming a file, changing the selection, or choosing JSONL keeps completed pages reusable.

The host checks workspace identity and remaining credits before dispatch. A missing credit adjustment or unexpected plan data blocks that route, even early in a new billing cycle. Each invocation pins new work to one eligible workspace. A follower waits for the existing owner of a page. Independent pages can finish out of order. The CLI writes them in order. A saved provider call ID lets a later invocation fetch the result without submitting another call.

| Exit | Meaning | Action |
|---|---|---|
| 0 | Complete | Use the output. |
| 1 | Processing failed or outcome uncertain | Read stderr. A known call can be retrieved by repeating the command. |
| 2 | Bad input or flags | Correct the source or options. |
| 75 | WSL, capacity, or credit unavailable | Restore access or wait for capacity. |
| 77 | No verified and authorized workspace | Check project rules, profile, and dashboard enrollment. |

Chandra gets one more decoding attempt when it repeats text. The helper refuses looping or truncated results. A normally blank PDF page keeps its heading. If the model only reports a picture, the client checks the source pixels before suppressing a caption on a completely white page. JSONL retains the model's original HTML.

The OCR execution limit is 1,500 seconds per batch. Speech allows 1,800 seconds per recording. The client waits up to 4,500 seconds for a call, including startup and queue time. A client timeout preserves the call ID when available.

Callers already waiting for a failed request receive the same terminal error. A later invocation can submit a fresh request. When a submission may have succeeded but the ID is missing, the helper blocks that key. Inspect the reported workspace's call history. Keep the pending file until you establish what happened. Only after confirming rejection, with no clients using the key, move the corresponding JSON file out of the cache and retry. Never delete a live lock file. An accepted call may outlive a disconnected client.

## Verify a change

For development on Heaven, run `scripts/vm --fast` or `scripts/vm --extended`
from the Git root with the Heaven CLI signed in. Review tracked changes
and stage new source files first. Linux CI also runs on Heaven. The Windows
and macOS client jobs use native GitHub runners. This leaves the production
Modal workspaces, GPU workers and shared cache unchanged.

To reproduce the offline checks inside a prepared Linux environment, run
these commands from the root after installing development dependencies.

```sh
uv build --wheel
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/ty check
.venv/bin/pytest --cov=transcribe --cov-report=term-missing
```

Linux system tests install the wheel outside the checkout. They also require jq, ripgrep, and FFmpeg. The live test is outside normal discovery. It requires a deliberately selected installed executable, approved workspace, and synthetic fixtures. Never point it at a directory of project documents.

For a live check, generate the references on a Mac with the Mónica and Samantha voices. Use `uv run --with pillow python scripts/fixtures.py /path/to/new-fixtures`. Copy those files to WSL. Select a configuration directory with exactly one enrolled workspace. Run this once per authorized deployment.

```sh
TRANSCRIBE_LIVE=synthetic-l4 \
TRANSCRIBE_FIXTURES=/path/to/fixtures \
TRANSCRIBE_BIN="$HOME/.local/bin/transcribe" \
XDG_CONFIG_HOME=/path/to/test-config \
.venv/bin/pytest tests/live
```

The full suite submits four book pages and two recordings through the CLI. It also cancels and recovers a separate image request by ID, then tests automatic language switching on two recordings, one with a silent intro. Check the worker logs for shared batches, then confirm that both idle worker counts return to zero.
