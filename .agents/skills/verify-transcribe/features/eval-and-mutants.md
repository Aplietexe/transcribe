# Eval and mutants

Offline quality evaluation (`tests/eval/test_quality_replay.py`) verifies OCR and ASR quality scorers against saved Chandra and WhisperX probe artifacts, while the standing mutation gate (`scripts/check_mutants.py`) injects 14 critical single-line bugs into disposable copies of `src/` and requires every mutant to be killed.

## Sub-features

- `scorer-self-tests` proves CER, WER, math token checks, table cell checks, and `detect_internal_speech_omissions()` fail on deliberately damaged outputs (deleted paragraphs, broken `<` math, dropped table cells, and deleted middle speech with an intact final timestamp).
- `saved-probe-replay` replays committed Chandra HTML and WhisperX JSONL artifacts in `tests/eval/fixtures/` through `render.markdown()` and the omission detector, catching the historical 210/300 word drop while passing the 1414-word varied recording.
- `standing-mutation-gate` runs 14 critical single-line mutants across `billing.py`, `host.py`, `cache.py`, `model.py`, `config.py`, `render.py`, and `cli.py` and fails if any mutant survives.

## How to get to it (user POV)

- Run `scripts/vm --feature eval-and-mutants` or `--extended`.
- Run `.venv/bin/python scripts/check_mutants.py` directly after modifying core invariants or tests.

## Driving it with verify-transcribe

Preconditions:

- `.venv` synced and `unshare -Urn` available.

- **Run eval replay and all 14 critical mutants.** Execute `scripts/vm --feature eval-and-mutants`. The eval replay and `tests/integration/test_verification.py` must pass with zero skips. A kill requires pytest exit 1 and a JUnit test failure with no errors or skips. Look for `KILLED:` for each mutant followed by `All 14 critical mutants killed.`.
- **Inspect surviving mutants immediately.** If a refactor changes a target line in `src/`, update the corresponding `Mutant` pattern in `scripts/check_mutants.py` rather than deleting or weakening the mutant.

## Gotchas

- `scripts/check_mutants.py` copies `src/` into disposable temporary directories and never modifies the checkout.
- Keep `tests/eval/fixtures/` small and committed so `tests/eval` works identically in fresh clones and GitHub Actions CI without external paths.
