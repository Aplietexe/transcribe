# Quality replay

Replay saved Chandra and WhisperX results to check OCR rendering and speech omissions offline.

## Sub-features

- `scorer-self-tests` checks character and word error rates, missing math symbols, dropped table cells, and gaps in speech with intact final timestamps.
- `saved-probe-replay` checks the rendered Chandra pages and distinguishes a 210-word result out of 300 expected words from a complete 1,414-word result.

## How to get to it (user POV)

Run `scripts/vm --feature quality-replay` to select `tests/eval`. Add `--extended` for the full offline suite with coverage, including installed-wheel tests. Both runs build a fresh wheel.

## Driving it with verify-transcribe

Preconditions: Use a clean checkout with the committed fixtures in `tests/eval/fixtures/`.

Run `scripts/vm --feature quality-replay`. Check for `OUTBOUND_BLOCKED_OK` and a nonempty JUnit report with zero skips, failures, and errors.
Confirm the report includes the saved probe replay and the damaged output cases in `tests/eval/`.

## Gotchas

The focused run builds and audits a fresh wheel, then runs the replay tests against the checkout. These behavior checks use saved model output. They cannot measure the quality of a new deployment.
