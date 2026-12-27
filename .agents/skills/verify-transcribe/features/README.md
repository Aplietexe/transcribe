# Transcribe verification map

This directory is the maintained source for verifying the user-facing guarantees of `transcribe`. Read this index before driving the built wheel, then follow every feature file affected by your change.

## Baseline preconditions

- Use the fresh wheel built by the full, extended or feature run and record its `sha256sum`.
- Drive only the freshly built `dist/transcribe_filter-*.whl` in isolated temporary venvs (never `~/.local/bin/transcribe`).
- Use `scripts/vm --doctor` to diagnose problems with `uv`, `python3`, `ffmpeg`, `ffprobe`, `jq`, `rg`, `.venv`, and unprivileged `unshare -Urn` with `lo` up.
- Keep every automated run inside disposable `HOME`, `XDG_CONFIG_HOME`, and `XDG_CACHE_HOME` directories. Never touch `~/.config/transcribe`, `~/.modal.toml`, `~/.cache/transcribe`, or live Modal deployments.

## Driving conventions

- Use `scripts/vm --feature <id>` for a focused run. For Tier 3, use `scripts/vm --extended`. Adding `--extended` to a feature runs the full offline suite with coverage. Both modes save evidence in `.audit/heaven-*/proof-<slug>/`.
- Billing, cache and wire runs include the installed-wheel system tests. Media, provider and quality runs exercise the checkout after the wheel audit. Choose `--full` or `--extended` to cover both in one run.
- Treat every command and test selector as literal. Keep quoted names and flags unchanged.
- For bespoke repros against the built wheel, always observe both CLI output (stdout/stderr/exit code) and an independent external effect (`FakeModalServer.service.accepted` count, on-disk cache JSON and permissions, or outbound-blocked socket check).
- Remove temporary fixtures on teardown, never `.audit/heaven-*/proof-<slug>/`.

## Proof and skip reporting

- Take the commit SHA and wheel digest from the same run's `run.log`. Record the exact commands, exit codes and observed outputs.
- Every `--full`, `--extended`, and `--feature` run asserts `tests > 0 and skipped == 0 and failures == 0 and errors == 0` in JUnit XML. Use `junit.xml` to identify the cases that ran. Read the test assertions for values that pytest captures on success.
- Live GPU tests (`tests/live/`) are opt-in and never run during automated offline verification; report that explicitly under limits.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior, followed by exactly four H2 sections in this order:

1. `Sub-features` lists short IDs with one line per behavior.
2. `How to get to it (user POV)` lists every CLI or config entry point.
3. `Driving it with verify-transcribe` starts with `Preconditions:` and pairs each action with an exact command and observable proof.
4. `Gotchas` lists traps that can invalidate or contaminate a verification run.

## Features

- [Billing and policy](./billing-and-policy.md) covers $0 spend protection, 30-day `verified_on`, `$0` billed / Plan Cost checks, workspace failover, project `[[rule]]` intersection, and exit 75 vs. 77.
- [Cache and deduplication](./cache-and-dedup.md) covers content-addressed cache keys, concurrent `flock` dedup, crash and lost-reply recovery, provenance verification, and retryable `Failed`.
- [Wire and clients](./wire-and-clients.md) covers `TR01` hello handshake, `wsl.exe`/`ssh -T` framing, UTF-16LE/UTF-8 banner detection, client-only wheel isolation, and CLI flags/stdin/pipes.
- [Media and rendering](./media-and-rendering.md) covers PDFium page rendering, image/TIFF/EXIF handling, FFmpeg/FFprobe delayed offsets and default audio track, and Chandra HTML/math/table/blank-page Markdown conversion.
- [Provider and workers](./provider-and-workers.md) covers the loopback `modal_proto` gRPC fake, real Modal 1.7.1 SDK inline/blob submit and fetch classification, worker batching/provenance, and lockfile contracts.
- [Quality replay](./quality-replay.md) checks character and word error rates, tables, math, and speech omissions offline.
