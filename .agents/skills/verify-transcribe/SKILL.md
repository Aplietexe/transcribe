---
name: verify-transcribe
description: "Verify transcribe changes against the built wheel, real FFmpeg/PDFium/flock primitives, and the loopback modal_proto gRPC fake inside network-isolated unshare -Urn with zero Modal credits. Use whenever proving a fix, running independent verification before merging, or auditing transcribe behavior."
---

# Verify Transcribe

Prove `transcribe` behavior by building the wheel, checking static and suppression guards, and driving the installed `transcribe` and `transcribe-host` executables (in both client-only and `[host]` venvs) against the loopback `modal_proto` gRPC fake inside `unshare -Urn` with outbound traffic blocked. Never trust a product reply alone or treat "tests pass" without recorded commands, wheel SHA-256, JUnit `skipped == 0` counts, and observed outputs as proof.

Read the [feature map](features/README.md) first and pick every feature affected by the change.

## Run on Heaven

Use `scripts/vm` from the Git root for offline Linux verification. It runs
this verifier in a disposable guest and copies the evidence back to
`.audit/heaven-*/`. Stage new source files before syncing. The manual build
and inspection commands below are for the isolated guest. Do not send
credentials, live fixtures or personal recordings to Heaven.

## Build & Launch

`transcribe` ships a single pure-Python wheel (`dist/transcribe_filter-*.whl`) installed in two modes: client-only on `pc`/`mac` (no `modal`) and `[host]` on `wsl` (`modal==1.7.1`). "Build & launch" means building a fresh wheel, auditing its `RECORD` (no `tests/`, `workers/`, `probes/`, `skill/`, or `.audit/`), and exercising isolated installed venvs inside disposable `HOME`/`XDG_CONFIG_HOME`/`XDG_CACHE_HOME` directories:

```sh
rm -rf dist && uv build --wheel
sha256sum dist/transcribe_filter-*.whl
```

- Always drive the freshly built `dist/transcribe_filter-*.whl` (never stale `~/.local/bin/transcribe`) and record its exact `sha256sum`.
- Never run automated checks against `~/.config/transcribe`, `~/.modal.toml`, `~/.cache/transcribe`, `~/.local/bin/transcribe`, or live Modal deployments unless explicitly authorized by the user with a budget cap.
- Parallel worktrees are safe because each checkout has its own `.venv/` and `dist/`, and every test creates private `tmp_path` directories and Unix sockets.

## Doctor

To diagnose a setup failure, run the preflight in a separate guest.

```sh
scripts/vm --doctor
```

The preflight inspects the following inside the fresh guest.
- `uv`, `python3`, `git`, `.venv`, and whether `.t3/setup-running` or `.t3/setup-failed` is present.
- Wheel SHA-256 and `RECORD` cleanliness when a wheel is present. A fresh doctor-only guest has no wheel.
- Host test dependencies: `ffmpeg`, `ffprobe`, `jq`, `rg`, and unprivileged `unshare -Urn` (with `ip link set lo up`).
- All three lockfiles (`uv.lock`, `workers/ocr/uv.lock`, `workers/speech/uv.lock`).

## Drive

Use the helper script for repeatable runs with persisted evidence in `.audit/heaven-*/proof-<slug>/`:

```sh
# Fast gate: lock checks, ruff, ty --error-on-warning, suppression guard, unit + eval tests
scripts/vm --fast

# One or more mapped features (comma-separated or repeated --feature; deduplicated into one run)
scripts/vm --feature cache-and-dedup
scripts/vm --feature billing-and-policy,cache-and-dedup,wire-and-clients

# Full offline suite inside unshare -Urn (outbound blocked) + installed-wheel system tests
scripts/vm --full

# Full CI parity: static + wheel audit + full offline suite (coverage + skipped == 0) + 14-mutant gate
scripts/vm --extended
```

Supported `--feature` IDs (see [features/README.md](features/README.md)):
- `billing-and-policy`
- `cache-and-dedup`
- `wire-and-clients`
- `media-and-rendering`
- `provider-and-workers`
- `eval-and-mutants`

`verify.sh` runtime details:
- **Multi-feature deduplication:** `--feature a,b,c` and repeated `--feature a --feature b` validate every feature ID, deduplicate the union of mapped test paths in deterministic order, and run static checks, wheel build/audit, and isolated `pytest` once (plus `check_mutants.py` once inside the same `unshare -Urn` namespace when `eval-and-mutants` or `--extended` is requested).
- **Linux `tmpfs` (`/dev/shm`) temp routing:** When `/dev/shm` is writable with sufficient free space (at least 512 MiB, or 1 GiB when `pytest-xdist` is active), `verify.sh` routes `TMPDIR`, `COVERAGE_FILE`, and `pytest --basetemp` to a per-run `/dev/shm/transcribe-verify-<pid>-*` directory cleaned up on `EXIT` (reclaiming pytest/coverage temp files before `check_mutants.py` and still executing every real `os.fsync`/`flock`/`os.replace` syscall), falling back cleanly to default temp directories otherwise.
- **Opportunistic `pytest-xdist` (`TRANSCRIBE_PYTEST_WORKERS`):** For `--full`, `--extended`, and `--feature` runs (not `--fast`), if `xdist` is importable in `.venv/bin/python`, `verify.sh` automatically passes `-n "${TRANSCRIBE_PYTEST_WORKERS:-4}"` to `pytest`. Set `TRANSCRIBE_PYTEST_WORKERS=0` to disable `xdist` (accepts `0`, a positive integer, `auto`, or `logical`).

For a bug fix or bespoke repro, install the built wheel into a disposable `mktemp -d` venv and drive `transcribe` with isolated `HOME`, `XDG_CONFIG_HOME`, and `XDG_CACHE_HOME`, observing both stdout/stderr/exit code and independent external effects (cache JSON files and permissions on disk, `FakeModalServer.service.accepted` call count, or worker provenance fields).

## Evidence

Store proof artifacts in `.audit/heaven-*/proof-<slug>/` (gitignored, preserved across cleanup). Every verification report must include:

1. **Commit SHA, clean tree, & wheel digest:** `git rev-parse HEAD`, `tree: clean` from `verify.sh` (never attribute dirty-tree proof to a commit SHA), plus `sha256sum dist/transcribe_filter-*.whl`.
2. **Feature IDs & exact commands run:** literal commands and exit codes.
3. **Observed product + external outputs:** CLI stdout/stderr/exit codes alongside independent verification (accepted call counts on `FakeModalServer`, on-disk cache entries, outbound-blocked canary, JUnit `tests > 0` with `skipped == 0`, and 14/14 mutants killed on `--extended`).
4. **Limits & unverified paths:** explicitly report any unmet host precondition (e.g., missing `unshare -Urn`, `ffmpeg`, `jq`, or `rg`) and note that live Modal GPU tests (`tests/live/`) were not run during offline verification. Never report a skipped test as verified.

## Cleanup

Clean up only resources owned by your run; **never delete `.audit/heaven-*/proof-<slug>/`**.

- **Processes:** kill only PIDs you spawned. Never run `pkill -f transcribe`, `pgrep | kill`, or kill by binary name/path.
- **Temp state:** remove only your private `mktemp -d` scratch directories after copying proof logs into `.audit/heaven-*/proof-<slug>/`.
