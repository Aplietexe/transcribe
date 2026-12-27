# Cache and deduplication

`transcribe-host` stores content-addressed raw worker results under `~/.cache/transcribe/<sha[:2]>/<sha>.json`, serializing per-key ownership with `flock` and atomic temp+`fsync`+`os.replace` writes so concurrent callers share work and ambiguous submissions never trigger duplicate GPU billing.

## Sub-features

- `single-submission-invariant` guarantees at most `1 + terminal_failures` accepted calls per cache key across concurrent callers, retries, and interruptions.
- `overlapping-page-dedup` lets two concurrent clients requesting overlapping page ranges submit each shared page once while emitting pages in ascending order.
- `crash-and-ambiguity-recovery` preserves completed pages across crashes, recovers saved call IDs without resubmitting, and blocks unresolved call-less `Pending` entries rather than blindly resubmitting.
- `provenance-and-validation` checks `app`, `settings`, `revision`, `sha256`, task kind, language, timestamp order and duration bounds before caching a worker result.
- `retryable-failed` shares a `Failed` entry with concurrent waiters on the same generation while allowing a fresh invocation to retry.

## How to get to it (user POV)

- Run `transcribe book.pdf > book.md`, then rerun `transcribe --jsonl --pages 1-2 book.pdf` or rename/copy the PDF to observe instant cache reuse.
- Launch two `transcribe` commands concurrently on overlapping page ranges (e.g., `1-2` and `2-4`).
- Interrupt a multi-page run mid-way and rerun to resume from completed pages or saved call IDs.

## Driving it with verify-transcribe

Preconditions:

- `verify.sh --doctor` passes with `.venv` and `unshare -Urn`.
- The VM runner builds a fresh wheel in `dist/`.

- **Run full cache-and-dedup feature suite.** Execute `scripts/vm --feature cache-and-dedup`. Runs `test_model.py`, `test_coordinator.py`, multi-workspace Hypothesis stateful machine (`test_histories.py`), spawned multi-process kill/overlap race tests (`test_races.py`), deterministic schedules (`test_schedules.py`), and installed-wheel concurrent dedup/recovery (`test_installed.py`) with `skipped == 0`.
- **Check the four-page window.** Find `test_sliding_window_cap_out_of_order_commit_and_stop_on_sibling_failure` in `junit.xml`. Its assertions cap concurrent fetches at four and prevent page 5 from starting when page 3 fails while page 2 is running.
- **Check private cache files.** Find `test_cold_pdf_image_and_delayed_video_journeys_via_loopback_modal` in the same report. It checks `mode & 0o077 == 0` on the three new entries and verifies that replay adds no provider calls.

## Gotchas

- Compatibility with 0.1.3 applies to disk records for unchanged keys. The current wire still requires `TR01` and `Hello`. An old `Pending` record has no payload digest to compare. Recovery by call ID still requires valid worker provenance, including a well-formed `sha256`. A missing call ID blocks resubmission. FLAC changed the speech key.
- Spawned race tests (`test_races.py`) use `multiprocessing.get_context("spawn")` to avoid multi-threaded `fork()` deadlocks after `FakeModalServer` threads run in the same pytest process.
- Never delete `.lock` files during live contention; removing a lock file while an owner holds it breaks mutual exclusion for subsequent openers.
