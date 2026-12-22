# Provider and workers

`ModalAccount` drives the unmodified `modal==1.7.1` SDK to submit OCR and Speech jobs (inline or blob-backed) and classify submit/fetch errors accurately, while `workers/app.py` executes batched Chandra OCR 2 and WhisperX large-v3 inference and echoes provenance metadata.

## Sub-features

- `loopback-modal-grpc` exercises the real `modal==1.7.1` SDK against `tests/fakes/modal_grpc.py` over `unix://` and loopback HTTP blob storage (with MD5 `ETag` and `x-idempotency-key` deduplication) at `$0`.
- `submit-and-fetch-classification` distinguishes pre-submit refusals (`NotSubmitted` 75/77/1, queue-full `ConflictError` before `InvalidError`, pre-call `blob_utils.py` upload failures) from ambiguous accept-then-drop failures, and maps `InputCancellation`, `NotFoundError`, `DeserializationError`, and remote `_process_result` tracebacks to `TerminalFailure` while preserving local deserialization `ExecutionError(cause=ModuleNotFoundError)` receipts.
- `worker-batching-and-provenance` isolates `prepare(image)` errors per unit inside OCR batches, hardens `speech_reply()`/`interval()` finiteness and sorting, and attaches `provenance` (`app`, `settings`, `revision`, `sha256`, `input_id`).
- `lockfile-and-deploy-contracts` verifies `src/transcribe/model.py` constants match `workers/app.py` and the locked `workers/{ocr,speech}/uv.lock` versions, and checks `scripts/deploy.py` strips `MODAL_*` and supports `--app`.

## How to get to it (user POV)

- Offline: run `transcribe` against `FakeModalServer` via `tests/integration/test_provider.py`, `test_deploy.py`, and `test_installed.py`.
- Live (explicit user authorization only): run `.venv/bin/python scripts/deploy.py <profile> --check` or deploy with `--app`.

## Driving it with verify-transcribe

Preconditions:

- `verify.sh --doctor` passes with `.venv` (including `modal==1.7.1`) and `unshare -Urn` (`lo` up).

- **Run full provider-and-workers feature suite.** Execute `bash .agents/skills/verify-transcribe/scripts/verify.sh --feature provider-and-workers`. Runs `tests/unit/test_contracts.py`, `tests/integration/test_worker_contracts.py`, `test_provider.py`, `test_workers.py`, and `test_deploy.py` inside `unshare -Urn` with `skipped == 0`.
- **Verify blob upload + accept-then-drop ambiguity.** Inspect `test_provider.py` (`test_submit_inline_blob_speech_and_refusals`): >8 KiB audio uploads through `_BlobStore` with MD5 `ETag`, failed PUT yields `NotSubmitted(75)` with 0 accepted calls, and accept-then-drop raises an ambiguous error (not `NotSubmitted`) with exactly 1 deduplicated accepted call.
- **Verify zero drift across lockfiles.** Confirm `tests/integration/test_worker_contracts.py` passes across `model.py`, `workers/app.py`, `workers/ocr/uv.lock`, and `workers/speech/uv.lock` (alongside client-only `tests/unit/test_contracts.py`).

## Gotchas

- `workers/app.py` lazy-imports GPU container libraries (`torch`, `vllm`, `whisperx`, `chandra`, `transformers`, `nltk`, `huggingface_hub`) that do not exist in the host CPU `.venv`; `scripts/check-suppressions.py` permits only `# ty: ignore[import-not-found]` on import lines strictly in `workers/app.py`.
- Live Modal deploys and `tests/live/` consume Starter credits and are hard-stopped in autonomous workflows unless explicitly authorized by the user.
