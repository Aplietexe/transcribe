# Cache and deduplication

`transcribe-host` stores content-addressed raw worker results under `~/.cache/transcribe/<sha[:2]>/<sha>.json`, serializing per-key ownership with `flock` and atomic temp+`fsync`+`os.replace` writes so concurrent callers share work and ambiguous submissions never trigger duplicate GPU billing.

## Sub-features

- `single-submission-invariant` guarantees at most `1 + terminal_failures` accepted calls per cache key across concurrent callers, retries, and interruptions.
- `overlapping-page-dedup` lets two concurrent clients requesting overlapping page ranges submit each shared page once while emitting pages in ascending order.
- `crash-and-ambiguity-recovery` preserves completed pages across crashes, recovers saved call IDs without resubmitting, and blocks unresolved call-less `Pending` entries rather than blindly resubmitting.
- `provenance-and-validation` validates `provenance` (`app`, `settings`, `revision`, `sha256`), task kind, language, monotonic timestamps, and duration bounds before caching `Complete` while keeping v0.1.3 on-disk entries readable.
- `retryable-failed` shares a `Failed` entry with concurrent waiters on the same generation while allowing a fresh invocation to retry.

## How to get to it (user POV)

- Run `transcribe book.pdf > book.md`, then rerun `transcribe --jsonl --pages 1-2 book.pdf` or rename/copy the PDF to observe instant cache reuse.
- Launch two `transcribe` commands concurrently on overlapping page ranges (e.g., `1-2` and `2-4`).
- Interrupt a multi-page run mid-way and rerun to resume from completed pages or saved call IDs.

## Driving it with verify-transcribe

Preconditions:

- `verify.sh --doctor` passes with `.venv` and `unshare -Urn`.
- Fresh wheel built in `dist/`.

- **Run full cache-and-dedup feature suite.** Execute `bash .agents/skills/verify-transcribe/scripts/verify.sh --feature cache-and-dedup`. Runs `test_model.py`, `test_coordinator.py`, multi-workspace Hypothesis stateful machine (`test_histories.py`), spawned multi-process kill/overlap race tests (`test_races.py`), deterministic schedules (`test_schedules.py`), and installed-wheel concurrent dedup/recovery (`test_installed.py`) with `skipped == 0`.
- **Verify bounded 4-page window and sibling-failure stop.** Inspect `test_coordinator.py` in the proof log: peak in-flight concurrency stays at 4, and failing page 3 while page 2 is running stops launching page 5.
- **Verify private permissions on disk.** Inspect `test_installed.py` (`test_cold_pdf_image_and_delayed_video_journeys_via_loopback_modal`): created cache files have `mode & 0o077 == 0`.

## Gotchas

- Spawned race tests (`test_races.py`) use `multiprocessing.get_context("spawn")` to avoid multi-threaded `fork()` deadlocks after `FakeModalServer` threads run in the same pytest process.
- Never delete `.lock` files during live contention; removing a lock file while an owner holds it breaks mutual exclusion for subsequent openers.
