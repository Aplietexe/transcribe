"""Real Modal 1.7.1 SDK integration tests against the local loopback gRPC server."""

import asyncio
import hashlib
import json
import random
from contextlib import AsyncExitStack
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import modal
import pytest
from grpclib.const import Status
from grpclib.exceptions import StreamTerminatedError
from modal._serialization import pickle_traceback, serialize
from modal._utils import async_utils, blob_utils, grpc_utils
from modal_proto import api_pb2

from tests.fakes.audio import speech_flac
from tests.fakes.modal_grpc import FakeModalServer, WorkspaceSpec, default_handler
from transcribe.billing import NotSubmitted, Router, TerminalFailure
from transcribe.cache import Cache, Pending, worker_result
from transcribe.config import Workspace
from transcribe.model import APP, Failure, Layout, Request
from transcribe.provider import QUEUE_FULL_MESSAGE, ModalAccount, classify_fetch

TODAY = datetime.now(UTC).date()


@pytest.fixture
def fast_retries(monkeypatch):
    async def sleep(delay, result=None):
        # async_utils also uses a long sleep as a cancellation sentinel.
        return await asyncio.sleep(0 if delay <= 60 else delay, result)

    local = SimpleNamespace(**vars(asyncio))
    local.sleep = sleep
    for module in (async_utils, blob_utils, grpc_utils):
        monkeypatch.setattr(module, "asyncio", local)


def _route(profile: str = "primary", name: str = "owner") -> Workspace:
    return Workspace(
        profile=profile,
        name=name,
        verified_on=TODAY,
        spend_limit=0,
        grant=30,
    )


def test_connect_remaining_and_identity_mismatch(tmp_path, monkeypatch, fast_retries):
    with FakeModalServer(tmp_path) as srv:
        toml = srv.configure_in_process(monkeypatch, tmp_path)

        async def scenario():
            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(_route("primary", "owner"), stack)
                assert await acct.remaining() == Decimal("25.19")

            async with AsyncExitStack() as stack:
                with pytest.raises(Failure, match="differs from enrollment") as err:
                    await ModalAccount.connect(_route("primary", "wrong-name"), stack)
                assert err.value.code == 77

            async with AsyncExitStack() as stack:
                with pytest.raises(Failure, match="could not read profile") as err:
                    await ModalAccount.connect(_route("nonexistent", "owner"), stack)
                assert err.value.code == 77

            with toml.open("a", encoding="utf-8") as f:
                f.write(
                    f'\n[bad]\ntoken_id = "ak-nope"\ntoken_secret = "as-nope"\nserver_url = "{srv.server_url}"\n'
                )
            async with AsyncExitStack() as stack:
                with pytest.raises(Failure, match="could not verify") as err:
                    await ModalAccount.connect(_route("bad", "owner"), stack)
                assert err.value.code == 77

            lookups_before = len(srv.service.lookups)
            srv.service.workspaces["owner"].lookup_error = (
                Status.UNAVAILABLE,
                "control plane restarting",
            )
            try:
                async with AsyncExitStack() as stack:
                    with pytest.raises(Failure, match="unreachable") as err:
                        await ModalAccount.connect(_route("primary", "owner"), stack)
                    assert err.value.code == 75
                    assert len(srv.service.lookups) > lookups_before
            finally:
                srv.service.workspaces["owner"].lookup_error = None

            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(_route("primary", "owner"), stack)
                billing_before = len(srv.service.billing_reads)
                srv.service.workspaces["owner"].billing_error = (
                    Status.UNAVAILABLE,
                    "billing timeout",
                )
                with pytest.raises(Failure) as err:
                    await acct.remaining()
                assert err.value.code == 75
                assert len(srv.service.billing_reads) > billing_before

                srv.service.workspaces["owner"].billing_error = (
                    Status.PERMISSION_DENIED,
                    "denied",
                )
                with pytest.raises(Failure) as err:
                    await acct.remaining()
                assert err.value.code == 77

                srv.service.workspaces["owner"].billing_error = None
                srv.service.workspaces["owner"].billed_cost = "0.25"
                with pytest.raises(Failure) as err:
                    await acct.remaining()
                assert err.value.code == 77

        asyncio.run(scenario())


def test_workspace_stream_reset_is_transient(tmp_path, monkeypatch, fast_retries):
    with FakeModalServer(tmp_path) as srv:
        srv.configure_in_process(monkeypatch, tmp_path)
        srv.service.workspaces["owner"].reset_lookup = True

        async def scenario():
            async with AsyncExitStack() as stack:
                with pytest.raises(Failure) as err:
                    await ModalAccount.connect(_route(), stack)
            assert isinstance(err.value.__cause__, StreamTerminatedError)
            assert err.value.code == 75

        asyncio.run(scenario())
        assert set(srv.service.lookups) == {"owner"}
        assert not srv.service.billing_reads and not srv.service.accepted


@pytest.mark.parametrize("status", [Status.PERMISSION_DENIED, Status.UNAUTHENTICATED])
def test_worker_lookup_denial_after_billing(tmp_path, monkeypatch, status):
    with FakeModalServer(tmp_path) as srv:
        srv.configure_in_process(monkeypatch, tmp_path)
        srv.service.workspaces["owner"].class_error = (status, "denied")
        req = Request(protocol=1, digest="1" * 64, kind="image", pages=(1,))

        async def scenario():
            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(_route(), stack)
                assert await acct.remaining() == Decimal("25.19")
                with pytest.raises(NotSubmitted) as err:
                    await acct.submit(req, b"page")
                assert err.value.code == 77

        asyncio.run(scenario())
        assert srv.service.class_lookups == ["OCR"]
        assert not srv.service.submit_attempts and not srv.service.accepted


def test_queue_full_after_unacknowledged_pipelined_input(tmp_path, monkeypatch):
    with FakeModalServer(tmp_path) as srv:
        srv.configure_in_process(monkeypatch, tmp_path)
        srv.service.workspaces["owner"].queue_full = True
        req = Request(protocol=1, digest="1" * 64, kind="image", pages=(1,))

        async def scenario():
            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(_route(), stack)
                with pytest.raises(NotSubmitted, match="input queue is full") as err:
                    await acct.submit(req, b"page")
                assert err.value.code == 75

        asyncio.run(scenario())
        assert srv.service.submit_attempts and srv.service.queue_rejections
        assert not srv.service.accepted


@pytest.mark.parametrize(
    ("worker", "unit", "blob"),
    [
        ("OCR", {"data": b"page", "lang": "auto", "page": 1}, False),
        ("OCR", {"data": b"page", "lang": "es"}, False),
        ("Speech", {"data": bytearray(9000), "lang": "en"}, True),
        ("Speech", {"data": bytes(9000), "lang": "fr"}, True),
    ],
)
def test_fake_rejects_invalid_worker_units(tmp_path, monkeypatch, worker, unit, blob):
    with FakeModalServer(tmp_path) as srv:
        srv.configure_in_process(monkeypatch, tmp_path)

        async def scenario():
            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(_route(), stack)
                cls = modal.Cls.from_name(
                    APP, worker, environment_name="main", client=acct.client
                )
                with pytest.raises(modal.exception.InvalidError):
                    await cls().recognize.spawn.aio(unit)

        asyncio.run(scenario())
        assert bool(srv.blobs.uploads) is blob
        assert srv.service.submit_attempts and not srv.service.accepted


def test_submit_inline_blob_speech_and_refusals(tmp_path, monkeypatch, fast_retries):
    with FakeModalServer(tmp_path) as srv:
        srv.configure_in_process(monkeypatch, tmp_path)
        ocr_req = Request(protocol=1, digest="1" * 64, kind="image", pages=(1,))
        sp_req = Request(
            protocol=1,
            digest="2" * 64,
            kind="speech",
            audio_format="flac",
            pages=(1,),
            lang="es",
        )

        async def scenario():
            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(_route("primary", "owner"), stack)
                c1 = await acct.submit(ocr_req, b"small-img")
                r1 = await acct.fetch(c1)
                assert isinstance(r1, dict) and r1["provenance"]["app"] == APP
                assert "input_id" not in r1["provenance"]
                inline = srv.service.calls[c1]
                assert (inline.worker, inline.lang) == ("OCR", "auto")
                assert inline.data == b"small-img" and not inline.blob_backed

                recording = speech_flac(tmp_path, random.Random(1).randbytes(32000))
                c2 = await acct.submit(sp_req, recording)
                r2 = await acct.fetch(c2)
                assert isinstance(r2, dict) and r2["language"] == "es"
                assert r2["provenance"]["input_id"] == f"in-{c2}"
                blob = srv.service.calls[c2]
                assert (blob.worker, blob.lang) == ("Speech", "es")
                assert blob.data == recording and blob.blob_backed
                assert srv.blobs.uploads

                before = len(srv.service.accepted)
                for status, msg, code in [
                    (Status.RESOURCE_EXHAUSTED, "quota exceeded", 75),
                    (Status.PERMISSION_DENIED, "forbidden", 77),
                    (Status.INVALID_ARGUMENT, "bad input", 1),
                    (Status.FAILED_PRECONDITION, QUEUE_FULL_MESSAGE, 75),
                ]:
                    attempts = srv.service.submit_attempts
                    srv.service.workspaces["owner"].submit_error = (status, msg)
                    with pytest.raises(NotSubmitted) as err:
                        await acct.submit(ocr_req, b"x")
                    assert err.value.code == code
                    assert srv.service.submit_attempts > attempts
                    assert len(srv.service.accepted) == before
                srv.service.workspaces["owner"].submit_error = None

                attempts = srv.service.submit_attempts
                puts_before = srv.blobs.put_attempts
                srv.blobs.fail_put = True
                with pytest.raises(NotSubmitted) as err:
                    await acct.submit(sp_req, recording)
                assert err.value.code == 75
                assert len(srv.service.accepted) == before
                assert srv.blobs.put_attempts > puts_before
                assert srv.service.submit_attempts == attempts
                srv.blobs.fail_put = False

                observed = []
                srv.service.on_submit = observed.append
                srv.service.workspaces["owner"].accept_then_drop = True
                with pytest.raises(
                    modal.exception.ServiceError,
                    match="connection lost after acceptance",
                ):
                    await acct.submit(ocr_req, b"accepted-then-dropped")
                assert srv.service.submit_attempts - attempts > 1
                (accepted,) = srv.service.accepted[before:]
                assert observed == [accepted]
                assert accepted.data == b"accepted-then-dropped"
                srv.service.workspaces["owner"].accept_then_drop = False

        asyncio.run(scenario())


def test_fetch_real_sdk_result_and_error_classification(
    tmp_path, monkeypatch, fast_retries
):
    with FakeModalServer(tmp_path) as srv:
        srv.configure_in_process(monkeypatch, tmp_path)
        req = Request(protocol=1, digest="3" * 64, kind="image", pages=(1,))

        async def scenario():
            async with AsyncExitStack() as stack:
                owner = await ModalAccount.connect(_route("primary", "owner"), stack)
                alt = await ModalAccount.connect(_route("alt", "alt"), stack)

                cid = await owner.submit(req, b"isolated")
                with pytest.raises(TerminalFailure, match="NotFoundError"):
                    await alt.fetch(cid)

                for status_enum in (
                    api_pb2.GenericResult.GENERIC_STATUS_TIMEOUT,
                    api_pb2.GenericResult.GENERIC_STATUS_INTERNAL_FAILURE,
                    api_pb2.GenericResult.GENERIC_STATUS_TERMINATED,
                ):
                    c = await owner.submit(req, b"status-case")
                    srv.service.calls[c].generic_result = api_pb2.GenericResult(
                        status=status_enum, exception="boom"
                    )
                    with pytest.raises(TerminalFailure):
                        await owner.fetch(c)

                for error in (
                    RuntimeError("CUDA OOM on worker"),
                    ValueError("bad worker state"),
                    FileNotFoundError("worker weights missing"),
                ):
                    c_user = await owner.submit(req, b"user-exc")
                    srv.service.calls[c_user].generic_result = api_pb2.GenericResult(
                        status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE,
                        data=serialize(error),
                        exception=str(error),
                    )
                    with pytest.raises(TerminalFailure, match=type(error).__name__):
                        await owner.fetch(c_user)

                with pytest.raises(FileNotFoundError) as missing:
                    blob_utils.get_file_upload_spec_from_path(
                        tmp_path / "weights", tmp_path
                    )
                tb, lines = pickle_traceback(missing.value, "ta-worker")
                assert tb and lines
                c_remote = await owner.submit(req, b"worker-blob-error")
                srv.service.calls[c_remote].generic_result = api_pb2.GenericResult(
                    status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE,
                    data=serialize(missing.value),
                    serialized_tb=tb,
                    tb_line_cache=lines,
                )
                with pytest.raises(TerminalFailure, match="FileNotFoundError"):
                    await owner.fetch(c_remote)

                c_cancel = await owner.submit(req, b"cancel-exc")
                srv.service.calls[c_cancel].generic_result = api_pb2.GenericResult(
                    status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE,
                    data=serialize(modal.exception.InputCancellation()),
                    exception="InputCancellation",
                )
                with pytest.raises(TerminalFailure, match="cancelled"):
                    await owner.fetch(c_cancel)

                c_trans = await owner.submit(req, b"transient")
                srv.service.calls[c_trans].fetch_error = (
                    Status.UNAVAILABLE,
                    "temporary network drop",
                )
                with pytest.raises(
                    modal.exception.ServiceError, match="temporary network drop"
                ):
                    await owner.fetch(c_trans)
                assert srv.service.calls[c_trans].fetches > 0
                srv.service.calls[c_trans].fetch_error = None
                recovered = await owner.fetch(c_trans)
                assert (
                    isinstance(recovered, dict)
                    and recovered["provenance"]["app"] == "transcribe-v1"
                )

        asyncio.run(scenario())


def test_fetch_missing_worker_module(tmp_path, monkeypatch):
    with FakeModalServer(tmp_path) as srv:
        srv.configure_in_process(monkeypatch, tmp_path)
        req = Request(protocol=1, digest="9" * 64, kind="image", pages=(1,))
        # Protocol 0 pickle of worker_only.ModelError(), unavailable on the host.
        data = b"cworker_only\nModelError\n(tR."

        async def scenario():
            async with AsyncExitStack() as stack:
                owner = await ModalAccount.connect(_route(), stack)
                success = await owner.submit(req, b"worker-only-result")
                srv.service.calls[success].generic_result = api_pb2.GenericResult(
                    status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS, data=data
                )
                with pytest.raises(modal.exception.DeserializationError) as local:
                    await owner.fetch(success)
                assert isinstance(local.value.__cause__, ModuleNotFoundError)

                failure = await owner.submit(req, b"worker-only-exception")
                srv.service.calls[failure].generic_result = api_pb2.GenericResult(
                    status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE, data=data
                )
                with pytest.raises(TerminalFailure, match="ExecutionError"):
                    await owner.fetch(failure)

        asyncio.run(scenario())


def test_local_deserialization_execution_error_is_not_terminal():
    try:
        try:
            raise ModuleNotFoundError("No module named 'numpy'")
        except ModuleNotFoundError as cause:
            raise modal.exception.ExecutionError(
                "Could not deserialize result"
            ) from cause
    except modal.exception.ExecutionError as exc:
        assert classify_fetch("fc-deser", exc) is None

    # Other ExecutionErrors and DeserializationError remain terminal.
    assert isinstance(
        classify_fetch("fc-exec", modal.exception.ExecutionError("server exec fail")),
        TerminalFailure,
    )
    assert isinstance(
        classify_fetch(
            "fc-ds", modal.exception.DeserializationError("pickle disabled")
        ),
        TerminalFailure,
    )


@pytest.mark.parametrize(
    "change,code,reads",
    [
        ("expired", 77, 1),
        ("depleted", 75, 2),
        ("charged", 77, 2),
        ("funded", 0, 2),
        ("fast", 0, 1),
    ],
)
def test_dispatch_after_worker_lookup(tmp_path, monkeypatch, change, code, reads):
    with FakeModalServer(tmp_path) as srv:
        srv.configure_in_process(monkeypatch, tmp_path)
        route = _route().model_copy(update={"verified_on": TODAY - timedelta(days=30)})
        req = Request(protocol=1, digest="b" * 64, kind="pdf", pages=(1, 2, 3, 4, 5))
        prepared = asyncio.Barrier(4)

        def today():
            if change == "expired" and srv.service.class_lookups:
                return TODAY + timedelta(days=1)
            return TODAY

        def clock():
            if change not in ("expired", "fast") and srv.service.class_lookups:
                return 60.0
            return 0.0

        async def media(page):
            if page == 5:
                return bytes([page])
            assert srv.service.billing_reads == ["owner"]
            if change == "depleted":
                srv.service.workspaces["owner"].adjustments["Credits"] = "-30"
            if change == "charged":
                srv.service.workspaces["owner"].billed_cost = "0.01"
            await prepared.wait()
            return bytes([page])

        async def recognize():
            async with AsyncExitStack() as stack:
                router = Router(
                    [route],
                    lambda w: ModalAccount.connect(w, stack),
                    today=today,
                    clock=clock,
                )
                cache = Cache(tmp_path, router)
                results = await asyncio.gather(
                    *(cache.recognize(req, page, media) for page in req.pages[:4]),
                    return_exceptions=True,
                )
                assert srv.service.billing_reads == ["owner"] * reads
                if not code:
                    assert srv.service.submit_attempts == len(srv.service.accepted) == 4
                    await cache.recognize(req, 5, media)
                return results

        results = asyncio.run(recognize())
        if code:
            failures = []
            for page, result in zip(req.pages[:4], results, strict=True):
                assert isinstance(result, Failure) and result.code == code
                key = req.key(page)
                path = tmp_path / key[:2] / f"{key}.json"
                if path.exists():
                    failures.append(json.loads(path.read_bytes())["code"])
            assert failures == [code]
            assert not srv.service.submit_attempts and not srv.service.accepted
        else:
            assert not any(isinstance(result, BaseException) for result in results)
            assert srv.service.submit_attempts == len(srv.service.accepted) == 5
            assert srv.service.billing_reads == ["owner"] * (reads + 1)
        assert srv.service.class_lookups == ["OCR"]


def test_resume_after_result_download_failure(tmp_path, monkeypatch, fast_retries):
    with FakeModalServer(tmp_path) as srv:
        srv.configure_in_process(monkeypatch, tmp_path)
        req = Request(protocol=1, digest="8" * 64, kind="image", pages=(1,))

        def store_result(call):
            srv.blobs.blobs["bl-result"] = serialize(default_handler(call))
            call.generic_result = api_pb2.GenericResult(
                status=api_pb2.GenericResult.GENERIC_STATUS_SUCCESS,
                data_blob_id="bl-result",
            )

        async def media(page):
            return b"page"

        async def recognize():
            async with AsyncExitStack() as stack:
                router = Router([_route()], lambda w: ModalAccount.connect(w, stack))
                return await Cache(tmp_path, router).recognize(req, 1, media)

        srv.service.on_submit = store_result
        srv.blobs.fail_get = True
        with pytest.raises(Failure, match="rerun to resume"):
            asyncio.run(recognize())
        (call,) = srv.service.accepted
        failed_downloads = len(srv.blobs.get_attempts)
        assert failed_downloads > 0
        key = req.key(1)
        receipt = tmp_path / key[:2] / f"{key}.json"
        assert json.loads(receipt.read_bytes())["call"] == call.call_id
        assert call.fetches == 1

        srv.blobs.fail_get = False
        result = asyncio.run(recognize())
        assert call.sha256[:8] in result.html
        assert len(srv.blobs.get_attempts) > failed_downloads
        assert set(srv.blobs.get_attempts) == {"bl-result"}
        assert call.fetches == 2
        assert srv.service.submit_attempts == len(srv.service.accepted) == 1
        assert json.loads(receipt.read_bytes())["result"] == result.model_dump()


def test_workspace_spec_supports_custom_app_names(tmp_path, monkeypatch):
    spec = WorkspaceSpec(
        name="staging",
        token_id="ak-st",
        token_secret="as-st",
        apps={("transcribe-rc1", "main"): {"OCR"}},
    )
    with FakeModalServer(tmp_path, workspaces=[spec]) as srv:
        srv.configure_in_process(monkeypatch, tmp_path)
        req = Request(protocol=1, digest="4" * 64, kind="image", pages=(1,))

        async def scenario():
            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(
                    _route("staging", "staging"),
                    stack,
                    app_name="transcribe-rc1",
                )
                cid = await acct.submit(req, b"rc")
                assert srv.service.calls[cid].app_name == "transcribe-rc1"
                digest = hashlib.sha256(b"rc").hexdigest()
                receipt = Pending(
                    key=req.key(1),
                    workspace="staging",
                    call=cid,
                    payload=digest,
                )
                result = worker_result(req, receipt, await acct.fetch(cid))
                assert isinstance(result, Layout) and digest[:8] in result.html

        asyncio.run(scenario())


def test_concurrent_submissions_share_lookups_until_deployment_disappears(
    tmp_path, monkeypatch
):
    with FakeModalServer(tmp_path) as srv:
        srv.configure_in_process(monkeypatch, tmp_path)
        pdf = Request(protocol=1, digest="5" * 64, kind="pdf", pages=(1, 2, 3, 4))
        speech = Request(
            protocol=1, digest="6" * 64, kind="speech", audio_format="flac", pages=(1,)
        )
        workers = srv.service.workspaces["owner"].apps[("transcribe-v1", "main")]

        async def scenario():
            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(_route(), stack)
                calls = await asyncio.gather(
                    *(acct.submit(pdf, bytes([n])) for n in pdf.pages)
                )
                assert len(set(calls)) == 4
                await acct.submit(speech, b"one")
                assert srv.service.class_lookups == ["OCR", "Speech"]

                workers.remove("OCR")
                with pytest.raises(NotSubmitted) as err:
                    await acct.submit(pdf, b"gone")
                assert err.value.code == 75
                assert len(srv.service.accepted) == 5
                workers.add("OCR")
                await acct.submit(speech, b"two")
                await acct.submit(pdf, b"back")
                assert srv.service.class_lookups == ["OCR", "Speech", "OCR"]

        asyncio.run(scenario())


def test_missing_worker_fails_all_waiters_before_submission_and_allows_retry(
    tmp_path, monkeypatch
):
    with FakeModalServer(tmp_path) as srv:
        srv.configure_in_process(monkeypatch, tmp_path)
        pdf = Request(protocol=1, digest="7" * 64, kind="pdf", pages=(1, 2, 3, 4))
        workers = srv.service.workspaces["owner"].apps[("transcribe-v1", "main")]
        workers.remove("OCR")

        async def scenario():
            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(_route(), stack)
                failures = await asyncio.gather(
                    *(acct.submit(pdf, bytes([n])) for n in pdf.pages),
                    return_exceptions=True,
                )
                assert all(
                    isinstance(err, NotSubmitted) and err.code == 75 for err in failures
                )
                assert srv.service.class_lookups == ["OCR"]
                assert not srv.service.submit_attempts and not srv.service.accepted

                workers.add("OCR")
                calls = await asyncio.gather(
                    *(acct.submit(pdf, bytes([n])) for n in pdf.pages)
                )
                assert len(set(calls)) == len(srv.service.accepted) == 4
                assert srv.service.class_lookups == ["OCR", "OCR"]

        asyncio.run(scenario())
