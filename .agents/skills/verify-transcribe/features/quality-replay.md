# Quality replay

Replay saved Chandra and WhisperX results to check OCR rendering and speech omissions offline.

## Sub-features

- `scorer-self-tests` checks character and word error rates, changed math signs, table cell contents and row order. Speech checks detect missing text even when word timings suggest a complete transcript.
- `saved-probe-replay` checks rendered Chandra pages and two WhisperX results. Only an excerpt survives for the short batch, so the test uses its recorded count of 210 words out of 300 expected. The long transcript contains all 1,414 expected words.

## How to get to it (user POV)

Run `scripts/vm --feature quality-replay` to select `tests/eval`. Add `--extended` for the full offline suite with coverage, including installed-wheel tests. Both runs build a fresh wheel.

## Driving it with verify-transcribe

Preconditions: Use a clean checkout with the committed fixtures in `tests/eval/fixtures/`.

Run `scripts/vm --feature quality-replay`. Check for `OUTBOUND_BLOCKED_OK` and a nonempty JUnit report with zero skips, failures, and errors.
Find `test_replay_saved_chandra_html`, `test_replay_saved_whisperx_runs`, `test_table_scorer_keeps_cell_contents_and_row_order` and both cases of `test_speech_omissions_follow_text_even_when_alignment_differs` in the report.

## Gotchas

The focused run builds and audits a fresh wheel, then runs the replay tests against the checkout. These behavior checks use saved model output. They cannot measure the quality of a new deployment.
