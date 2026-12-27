---
name: transcribe
description: Transcribe PDFs, scanned images, audio, and video to searchable Markdown or JSONL with the `transcribe` CLI. Use whenever an agent needs text from PDFs, scans, screenshots, recordings, or lectures on wsl, pc, or mac, or needs help with transcribe flags, project rules, saved results, or exit codes.
---

# Transcribe

`transcribe` is installed on `wsl`, `pc` and `mac`. It reads one PDF, image, recording or video and writes its text to stdout. It picks the GPU, stays free, and reuses what any agent on any of the computers has transcribed before.

```sh
transcribe book.pdf > book.md
transcribe --pages 1-5,12 book.pdf | rg 'theorem'
transcribe --jsonl book.pdf | jq .
transcribe --lang es lecture.mp4 > lecture.txt
transcribe - < scan.png
```

- **Pages** start at 1. They come out once, in order, each under a `## Page N` heading.
- **Speech** can be English or Spanish. Add `--lang es` or `--lang en` if a short clip or an accent is taken for the other language.
- **The first run after a pause can take several minutes** while the model starts. Do not stop it after one minute. If it was stopped, run the same command again: it picks up the work that is already running.
- **Check the exit code before you use the file.** After an error, the output holds only the pages before it.

| Exit | Meaning | What to do |
|---|---|---|
| 0 | Complete | Use the output |
| 1 | Failed | Read stderr and run it again once |
| 2 | Wrong input or options | Correct the command or the file |
| 75 | WSL, Modal or free credit not available now | Try again later |
| 77 | Not allowed | Read stderr. A project rule forbids it, or the owner has to look at the Modal account |

Some projects forbid `transcribe` or limit it. It finds their rules by the path of the file and the current folder. With `-` it does not know the path, so run it from inside the project.

Do not change `~/.config/transcribe`, `~/.modal.toml` or `~/.cache/transcribe`, and do not deploy workers, unless the owner asks.
