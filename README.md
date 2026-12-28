# transcribe

Writes the text of a PDF, image, recording or video to stdout, as Markdown or JSONL.

```sh
transcribe book.pdf > book.md
transcribe --pages 2,5-8 book.pdf | rg 'teorema'
transcribe --lang es lecture.mp4
transcribe --jsonl - < scan.png | jq .
```

[requirements.md](requirements.md) says what it does, and [skill/SKILL.md](skill/SKILL.md) how agents use it.

## How it works

The command checks the project rules and starts the helper, `transcribe-host`, on WSL, with the file as its stdin. The helper looks for saved text. What is missing it draws or converts, sends to the workers at Modal, saves and writes out. It reads the file only if something is missing, so saved text comes back without sending the file.

The workers are two models on GPUs of their own: [Chandra](https://github.com/datalab-to/chandra) for pages, and [WhisperX](https://github.com/m-bain/whisperX) for speech. They start when there is work and stop after it.

Text is saved in `~/.cache/transcribe` on WSL, in a folder for each file, named after its content. For work that is still running, the folder holds the number that Modal gave it. Whoever asks for the same page finds that number and waits for the same work. Nothing is ever removed. To run something again, delete its files there.

## Install

You need [uv](https://docs.astral.sh/uv/) on all three computers, and FFmpeg on WSL.

On WSL, in this repository:

```sh
uv build --wheel --clear
uv export --quiet --locked --no-dev --extra host --no-emit-project --no-hashes -o dist/versions.txt
uv tool install --python 3.12 -c dist/versions.txt "$(ls dist/*.whl)[host]"
```

Copy the wheel to Windows and the Mac, and install it there without the extra:

```sh
uv tool install --python 3.12 transcribe_filter-0.2.0-py3-none-any.whl
```

The Mac reaches the helper with `ssh wsl`, which must work without a password. Set `ServerAliveInterval` for that name, so that ssh notices a lost connection. Windows uses `wsl.exe`, and Ubuntu has to be its default distribution.

Install the same version everywhere, and deploy the workers again when `workers/` or `RECOGNIZER` has changed.

## Workspaces at Modal

Each workspace needs the Starter plan and a **monthly spend limit of $0** on its billing page. Transcribe cannot see that limit, and relies on it. A usage limit is something else.

Log in with `modal token new --profile my-profile`, and list the workspaces on WSL in `~/.config/transcribe/config.toml`. Transcribe uses the first one that has credit left.

```toml
[[workspace]]
profile = "my-profile"
name = "my-workspace"
```

Then deploy the workers to each:

```sh
MODAL_PROFILE=my-profile uv run --locked --extra host modal deploy workers/app.py
```

The first work after this takes several minutes, because Modal then keeps [a copy of the loaded model](https://modal.com/docs/guide/memory-snapshots) for later starts. [AGENTS.md](AGENTS.md#checks) says how to check a deployment.

The model that times Spanish words is licensed [for non-commercial use](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.VOXPOPULI_ASR_BASE_10K_ES.html).

## Project rules

A rule says which workspaces may see the files of a folder. With an empty list, Transcribe refuses them. If several rules apply, only what all of them allow is left. Rules go in `~/.config/transcribe/config.toml` on the computer where the command runs.

```toml
[[rule]]
path = "~/private-course"
allow = ["my-workspace"]

[[rule]]
path = "~/exams"
allow = []
```
