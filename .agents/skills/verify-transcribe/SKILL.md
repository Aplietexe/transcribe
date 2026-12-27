---
name: verify-transcribe
description: "Verify transcribe changes against the built wheel, real FFmpeg/PDFium/flock primitives, and the loopback modal_proto gRPC fake inside network-isolated unshare -Urn with zero Modal credits. Use whenever proving a fix, running independent verification before merging, or auditing transcribe behavior."
---

# Verify Transcribe

Prove `transcribe` behavior by building the wheel, checking static and suppression guards, and driving the installed `transcribe` and `transcribe-host` executables (in both client-only and `[host]` venvs) against the loopback `modal_proto` gRPC fake inside `unshare -Urn` with outbound traffic blocked. Never trust a product reply alone or treat "tests pass" without recorded commands, wheel SHA-256, JUnit `skipped == 0` counts, and observed outputs as proof.

Read the [feature map](features/README.md) first. Use each affected feature's filename without `.md` as its ID.

## Run on Heaven

For iteration, [reuse a private checkout](../../../AGENTS.md#heaven-for-linux-verification).
For proof, run `scripts/vm --feature <id>`, `--full` or `--extended` from the Git root. The runner copies evidence from a fresh guest to
`.audit/heaven-*/` before deletion. The manual commands below are for that isolated environment.

## Build & Launch

`transcribe` ships one pure-Python wheel. The client install on Windows and macOS excludes Modal. The WSL helper uses the `[host]` extra with `modal==1.7.1`. Neither install requires the development group, which includes NumPy.

Full, extended and focused VM runs build the wheel and audit its archive and `RECORD`. Only suites that select `tests/system/test_installed.py` exercise the installed client and host in private venvs. Other tests use the development checkout. Use these commands for a manual build and audit in the guest.

```sh
rm -rf dist && uv build --wheel
python3 scripts/verify_gates.py wheel
```

- Always drive the freshly built `dist/transcribe_filter-*.whl` (never stale `~/.local/bin/transcribe`) and record its exact `sha256sum`.
- Never run automated checks against `~/.config/transcribe`, `~/.modal.toml`, `~/.cache/transcribe`, `~/.local/bin/transcribe`, or live Modal deployments unless explicitly authorized by the user with a budget cap.
- Give concurrent runs separate checkouts. Each build replaces `dist/`.

## Drive

Run `scripts/vm --doctor` to diagnose missing tools, failed dependency setup or unavailable network isolation.

When run directly, `.agents/skills/verify-transcribe/scripts/verify.sh` waits up to 180 seconds for active worktree setup before using `uv`. If setup failed, inspect `.t3/setup-failed`, fix the cause and rerun `scripts/setup-worktree.sh`.

Direct `--doctor --require-wheel` checks an existing archive. Direct `--feature <id> --no-build` records diagnostics for a reused wheel. Neither establishes which revision built it. Extended runs always build a fresh wheel and run the full suite.

```sh
# Fast gate: lock checks, ruff, ty --error-on-warning, suppression guard, unit + eval tests
scripts/vm --fast

# One mapped feature with persisted evidence in .audit/heaven-*/proof-<feature>-<ts>/
scripts/vm --feature cache-and-dedup

# Full offline suite inside unshare -Urn (outbound blocked) + installed-wheel system tests
scripts/vm --full

# Static checks, wheel audit and the full offline suite with branch and subprocess coverage
scripts/vm --extended
```

For a bug fix or bespoke repro, install the built wheel into a disposable `mktemp -d` venv and drive `transcribe` with isolated `HOME`, `XDG_CONFIG_HOME`, and `XDG_CACHE_HOME`, observing both stdout/stderr/exit code and independent external effects (cache JSON files and permissions on disk, `FakeModalServer.service.accepted` call count, or worker provenance fields).

## Evidence

Find `run.log` and `junit.xml` in the run's `.audit/heaven-*/proof-<slug>/` directory. Direct runs write under `.audit/` in the guest. Only direct `verify.sh` runs accept `--evidence-dir <path>`. Supply an absolute path or one relative to your working directory. Choose a directory with no previous log or JUnit report. Keep evidence outside `src/` and `dist/` because the build packages the source tree and replaces `dist/`.

For a proof run, include the following in the report.

1. **Commit and wheel.** Read the commit SHA, `tree: clean` and the wheel's SHA-256 from the same `run.log`. The VM runner downloads reports and deletes the guest wheel. A local wheel can have the same name and different contents. Never attribute dirty-tree results to a commit.
2. **Feature IDs & exact commands run:** literal commands and exit codes.
3. **Observed results.** Record `OUTBOUND_BLOCKED_OK`, nonempty JUnit counts with zero skips, failures and errors, and coverage for `--extended`. Match JUnit cases to their assertions. Passing tests usually capture CLI output and check fake-server counters without printing them. Quote raw output only if you observed it.
4. **Limits & unverified paths:** explicitly report any unmet host precondition (e.g., missing `unshare -Urn`, `ffmpeg`, `jq`, or `rg`) and note that live Modal GPU tests (`tests/live/`) were not run during offline verification. Never report a skipped test as verified.

## Cleanup

Clean up only resources owned by your run; **never delete `.audit/heaven-*/proof-<slug>/`**.

- **Processes:** kill only PIDs you spawned. Never run `pkill -f transcribe`, `pgrep | kill`, or kill by binary name/path.
- **Temp state:** remove only your private `mktemp -d` scratch directories after copying proof logs into `.audit/heaven-*/proof-<slug>/`.
