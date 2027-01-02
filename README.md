# transcribe

Writes the text of a PDF, image, audio recording, or video to stdout as Markdown or JSONL.

```sh
transcribe book.pdf > book.md
transcribe --pages 2,5-8 book.pdf | rg 'teorema'
transcribe --lang es lecture.mp4
transcribe --jsonl - < scan.png | jq .
```

See [requirements.md](requirements.md) for the specification and [skill/SKILL.md](skill/SKILL.md) for how agents use the CLI.

## How it works

The CLI invokes `transcribe-host` on a Linux host (locally on Linux, via `wsl.exe` on Windows, or over SSH on macOS) with the input file on stdin. The helper checks `~/.cache/transcribe` first and reads stdin only when something is missing, so cached text comes back without sending the file. Missing pages or recordings are rendered or converted, sent to Modal GPU workers, cached, and streamed to stdout.

Two Modal workers handle recognition on separate GPUs, [Chandra](https://github.com/datalab-to/chandra) for pages and [WhisperX](https://github.com/m-bain/whisperX) for speech. Each starts on demand and scales down when idle.

Cached results live under `~/.cache/transcribe/<RECOGNIZER>/<sha256>/` on the host machine. For work still running at Modal, the directory stores the Modal call ID so concurrent or subsequent commands attach to the same run. Cache entries are not evicted automatically, so delete a directory there to force a fresh run.

## Install

You need [uv](https://docs.astral.sh/uv/) on every machine running the CLI and FFmpeg on the Linux host.

On the Linux host, from this repository:

```sh
uv build --wheel --clear
uv export --quiet --locked --no-dev --extra host --no-emit-project --no-hashes -o dist/versions.txt
uv tool install --python 3.12 -c dist/versions.txt "$(ls dist/*.whl)[host]"
```

Copy the built wheel from `dist/` to Windows and macOS and install it there without the `host` extra:

```sh
uv tool install --python 3.12 <path-to-wheel>
```

On macOS, the CLI connects with `ssh wsl`, so configure an SSH host alias named `wsl` pointing at the Linux host with passwordless login and `ServerAliveInterval` set to detect dropped connections. On Windows, the CLI invokes `wsl.exe` against the default WSL distribution.

To check an installation, send it a white picture. The date makes it a new one each time. This needs no credit, and it has to exit 0 and print nothing:

```sh
echo "P1 1 1 0 # $(date)" | transcribe -
```

Keep the same version installed on the host and all clients, and redeploy the workers whenever `workers/` or `RECOGNIZER` changes.

## Workspaces at Modal

Each workspace needs the Starter plan and a monthly spend limit of $0 on its billing page (not a usage limit). Transcribe cannot read that setting and relies on it to prevent charges.

Log in with `modal token new --profile my-profile` and list workspaces in order on the host in `~/.config/transcribe/config.toml`. Transcribe picks the first workspace with free credit remaining.

```toml
[[workspace]]
profile = "my-profile"
name = "my-workspace"
```

Deploy the workers to each workspace:

```sh
MODAL_PROFILE=my-profile uv run --locked --extra host modal deploy workers/app.py
```

While it builds the image, Modal starts Chandra once on a GPU. That takes three minutes, costs less than a dollar of credit, and keeps the compiled kernels in the image. It only happens again when the image of the worker for pages changes.

The first run after a deploy takes one to three minutes while Modal captures [a memory snapshot](https://modal.com/docs/guide/memory-snapshots) of the loaded model for faster subsequent starts. Modal needs one snapshot per region, so another early run can take that long too. See [AGENTS.md](AGENTS.md#verification-reviews-and-shipping) for how to verify a deployment.

The Spanish word-alignment model is licensed [for non-commercial use](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.VOXPOPULI_ASR_BASE_10K_ES.html).

[draft.safetensors](workers/ocr/engine/draft.safetensors) changes the draft head of [Chandra OCR 2](https://huggingface.co/datalab-to/chandra-ocr-2). It was trained on text that Chandra wrote, and is licensed under [Chandra's terms](workers/ocr/engine/draft.LICENSE), which restrict its use.
