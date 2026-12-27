# Provider and workers

`ModalAccount` drives the unmodified `modal==1.7.1` SDK to submit OCR and Speech jobs (inline or blob-backed) and classify submit/fetch errors accurately, while `workers/app.py` executes batched Chandra OCR 2 and WhisperX large-v3 inference and echoes provenance metadata.

## Sub-features

- `loopback-modal-grpc` exercises the real `modal==1.7.1` SDK against a local gRPC service and loopback HTTP blob storage. The fake checks idempotency keys without contacting Modal.
- `submit-and-fetch-classification` distinguishes a refused submission from a lost reply after acceptance. A local blob download failure or missing module while decoding a successful result preserves the saved call ID. Confirmed worker failures are terminal, including worker file errors and remote exceptions the host cannot decode.
- `worker-batching-and-provenance` isolates OCR preparation errors per page and keeps replies in input order. Each success requires `app`, `settings`, `revision` and `sha256`. Speech also supplies the optional `input_id`. OCR logs only the first input ID for a batch.
- `lockfile-and-deploy-contracts` verifies `src/transcribe/model.py` constants match `workers/app.py` and the locked `workers/{ocr,speech}/uv.lock` versions, and checks `scripts/deploy.py` strips `MODAL_*` and supports `--app`.

## How to get to it (user POV)

- Use the provider feature to exercise the SDK against `FakeModalServer`. For the installed CLI against the same fake, run `scripts/vm --full`.
- Live (explicit user authorization only): run `.venv/bin/python scripts/deploy.py <profile> --check` or deploy with `--app`.

## Driving it with verify-transcribe

Preconditions:

- The guest needs `uv sync --locked --extra host` and loopback networking inside `unshare -Urn`. The VM runner prepares both.

- **Run full provider-and-workers feature suite.** Execute `scripts/vm --feature provider-and-workers`. Runs `tests/unit/test_contracts.py`, `tests/integration/test_worker_contracts.py`, `test_provider.py`, `test_workers.py`, and `test_deploy.py` inside `unshare -Urn` with `skipped == 0`.
- **Check refusals.** Both cases of `test_worker_lookup_denial_after_billing` require code `77` before any submission attempt. In `test_queue_full_after_unacknowledged_pipelined_input`, the fake returns an empty `FunctionPutInputs` response to the pinned SDK. This and the separate synthetic gRPC queue error in `test_submit_inline_blob_speech_and_refusals` give code `75` without accepting work.
- **Check submissions.** Find `test_submit_inline_blob_speech_and_refusals` in `junit.xml`. It checks inline OCR and blob-backed FLAC. A failed upload gives `NotSubmitted` with code `75` and no additional acceptance. A lost reply after acceptance adds exactly one accepted call.
- **Check recovery.** `test_resume_after_result_download_failure` reads the saved receipt and confirms the second fetch succeeds with just one submission. `test_fetch_missing_worker_module` distinguishes an unreadable success from an unreadable worker exception. `test_fetch_real_sdk_result_and_error_classification` covers remote file errors.
- **Check worker contracts.** `test_settings_strings_match_worker_constants_and_locks` checks the model and worker settings against both worker locks. `test_ocr_batch_replies_per_unit_in_order_with_one_engine_call` checks per-page digests and the batch log's `first_input`.

## Gotchas

- `workers/app.py` loads worker libraries such as Torch, vLLM and WhisperX lazily. Both worker environments include NumPy. The root project lists NumPy only as a development dependency. Neither client nor host installs require it. `test_app_imports_without_gpu_libraries` checks which modules loaded when importing the app, even when a module is installed.
- Live Modal deploys and `tests/live/` consume Starter credits and are hard-stopped in autonomous workflows unless explicitly authorized by the user.
