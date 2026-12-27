# Working on Transcribe

Read [README.md](README.md) for installation, enrollment, project rules, and exit codes. Keep [skill/SKILL.md](skill/SKILL.md) in sync whenever CLI flags, output formats, exit codes, cache behavior, or operational constraints change.

## How to approach a change

See [assumptions.md](assumptions.md) for the assumptions Transcribe relies on.

- State material assumptions and tradeoffs before implementing. If two interpretations would change the CLI, wire protocol, cache key, or billing contract, surface them and ask.
- Choose the smallest design that solves the actual problem. Point out simpler options. Avoid speculative configuration, trivial single-use helpers, and wrappers that only forward calls.
- For a bug, ask what made the wrong code easy to write. Find who owns the state, where the invariant belongs, and which other paths can break it. Fix the shared cause, even when that requires a larger refactor.
- Remove code and tests your change makes obsolete. Mention unrelated dead code. Preserve other agents' work.

## Guarantees

- **Zero paid overages ($0 spend protection):** Never submit work to a Modal workspace without verifying workspace identity, a non-expired (<31 day) `verified_on` date, `spend_limit == 0`, `$0` billed cost, zero unexpected plan cost, and sufficient Starter credit headroom. Fail closed with exit `77` on policy/auth/billing anomalies and exit `75` on transient unavailability or insufficient credit.
- **Single submission under healthy execution and ambiguity:** Content-addressed cache entries in `~/.cache/transcribe` serialize per-key ownership with `flock` and atomic temp+`fsync`+`os.replace` writes. Concurrent callers on the same page share one submission. A lost submission reply without a saved call ID blocks that key as unresolved rather than blindly resubmitting.
- **Provenance and result validation:** Every worker reply must echo valid `provenance` (`app`, `settings`, `revision`, `sha256`) matching the dispatched request before entering the cache, and both host and client validate result kind, language, timestamp ordering, and duration bounds.
- **Project scope enforcement:** On `wsl`, `pc`, and `mac`, intersect `[[rule]]` policies across the input path, resolved symlink path, and current working directory (NFC-normalized, case-insensitive on macOS, Windows, and `/mnt/<drive>`). Empty `allow = []` forbids automatic transcription.
- **Clean Unix filter framing:** `transcribe-host` begins every session with the `b"TR01"` + `Hello` handshake so SSH/WSL banners fail fast as exit `75`. Stdout carries only Markdown or JSONL; progress and warnings go to stderr.

## Model the rules in code

- Give each invariant one owner. Model rules with Pydantic v2 boundary types, strict `exact_int` validators (rejecting `bool`/`float`), and tagged union cache entries (`Pending | Complete | Failed`).
- Validate disk, configuration, wire, and worker data at entry. Reject malformed data instead of silently repairing it.
- Always use `uv` (never `pip`) and keep all three lockfiles current (`uv.lock`, `workers/ocr/uv.lock`, `workers/speech/uv.lock`).
- Keep `src/transcribe/` client dependencies lightweight: `modal` lives strictly in the `[host]` optional extra so `pc` and `mac` install without `modal`, PyTorch, or CUDA.
- Never add lint or type suppressions (`# noqa`, `# ruff: ignore`, `# ruff: file-ignore`, `# ruff: disable`, `# isort: skip*`, `# fmt: off/skip`, `# yapf: disable/enable`, `@no_type_check`, `# type: ignore`, `# ty: ignore`, `# pyright: ignore`, `.ignore` files, `.gitignore` rules hiding tracked files, or `[tool.ruff*]`/`[tool.ty*]` suppressions in `pyproject.toml`) in `src/`, `scripts/`, or `tests/`. Fix diagnostics at their cause. (Only GPU-container-only lazy imports inside `workers/app.py` may carry `# ty: ignore[import-not-found]`.)

## Parallel-agent safety

- Never kill processes by pattern. Never run `pkill -f transcribe`, `pgrep | kill`, or kill by binary name or path: parallel worktrees and live sessions run their own `transcribe`, `transcribe-host`, and `FakeModalServer` fixtures. Kill only PIDs you spawned.
- Never touch live user state or live Modal infrastructure in automated checks. Keep tests inside isolated temporary `HOME`, `XDG_CONFIG_HOME`, and `XDG_CACHE_HOME` directories. Never edit `~/.config/transcribe`, `~/.modal.toml`, `~/.cache/transcribe`, `~/.local/bin/transcribe`, deploy Modal workers, or run `tests/live/` without explicit user authorization.
- Respect worktree setup markers. If `.t3/setup-running` exists and names a live PID, wait for `.t3/setup-done` (or inspect `.t3/setup-failed`) before running `uv` commands in the worktree.

## Heaven for Linux verification

Use the global `heaven` skill. Keep edits, Git and light checks local. If Heaven is unavailable, report the blocker and continue light work.
Review the history and tracked changes sent by `scripts/vm`. Stage new files first.
Keep login secrets, recordings, personal documents, real caches and live Modal access off the VM.

For repeated checks, set up a private checkout once. Repeat only the `exec` line after syncing relevant edits.

```sh
id=$(scripts/vm --dev)
hvn sandbox exec "$id" --cwd /home/ubuntu/transcribe --execution-timeout 5m -- 'sudo -Hu ubuntu .agents/skills/verify-transcribe/scripts/verify.sh --fast'
```

Sync with `hvn sandbox upload`, accounting for deletions. Update dependencies with `uv sync --locked --extra host` as `ubuntu` when they change.
Pause between sessions, resume with limits and delete your VM when done. After an interruption, check the printed
ID or name. The idle timer is two minutes and the hard limit is 45 minutes.

For a single check or PR proof, use `scripts/vm --fast`, `--feature ID`, `--full` or `--extended`.
These run in a fresh VM from the same tools snapshot and delete it on exit. Only the last three download evidence.

## Verification

- Pick the cheapest test that can catch the defect: unit tests for local rules/billing/rendering/contracts, integration tests against real FFmpeg/PDFium/locks and the loopback `modal_proto` gRPC fake (`tests/fakes/modal_grpc.py`), Hypothesis stateful histories + spawned race tests for cache/dedup/crash recovery, installed-wheel system tests (client-only + host venvs) inside `unshare -Urn`, and offline quality replay (`tests/eval/`).
- Use manual mutations only for one-off checks in disposable copies. Confirm the same behavior test passes on clean code and fails for the intended reason. Keep the test and discard the mutations, patches, and scripts that reapply them.
- Separate ephemeral proof from permanent tests. Every PR needs real proof (exact commands, built wheel SHA-256, observed outputs, and `skipped == 0` JUnit counts). Add a permanent test only when it guards a realistic regression in a real invariant.
- Ordinary development and CI must consume **$0 Modal credits** and pass with outbound network traffic blocked (`unshare --net` / `unshare -Urn` with `lo` up).
- Use a fresh VM for PR proof. Run `--full`, `--extended` or the affected `--feature ID` before a manual PR. Factory authors run `--fast` because an independent verifier checks the pushed commit. Report what ran and what remains unverified.

## Pull requests

- Never push directly to `main`. Work on a branch and open a pull request against `main` using `.github/pull_request_template.md`.
- Record exact verification commands, built wheel SHA-256, and observed outputs in the PR body.
- Keep the required `Check` workflow green. Never weaken lints, add suppressions, weaken behavior checks, silently skip tests, or use `--admin` to bypass branch protection.

## Project skills

Operator skill (installed globally for daily CLI use):
- `skill/`: operator skill (`$transcribe`) for agents using the installed `transcribe` CLI.

Repo-local development skills live in `.agents/skills/` (symlinked under `.claude/skills/`, never installed globally):
- `verify-transcribe`: build the wheel, doctor the environment, drive feature-map journeys against the installed wheel and loopback Modal gRPC fake, capture proof under `.audit/`, and clean up safely.
- `cross-review`: run a read-only cross-model review loop or 3-family council audit via `delegate_task` using a model family different from the author.
- `transcribe-ship`: risk-tiered shipping workflow (`full-stop` default, `full-send` opt-in) combining `t3-pstack` audits, independent artifact verification, hard-stop triggers, and atomic `--match-head-commit` CLI merges.
