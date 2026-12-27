"""Real Modal 1.7.1 SDK integration tests against the local loopback gRPC server."""

import asyncio
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from decimal import Decimal

import modal
import pytest
from grpclib.const import Status
from modal._serialization import serialize
from modal._utils.function_utils import _process_result
from modal_proto import api_pb2

from tests.fakes.modal_grpc import FakeModalServer, WorkspaceSpec
from transcribe.billing import NotSubmitted, TerminalFailure
from transcribe.config import Workspace
from transcribe.model import Failure, Request
from transcribe.provider import QUEUE_FULL_MESSAGE, ModalAccount, classify_fetch

TODAY = datetime.now(UTC).date()


def _route(profile: str = "primary", name: str = "owner") -> Workspace:
    return Workspace(
        profile=profile,
        name=name,
        verified_on=TODAY,
        spend_limit=0,
        grant=30,
    )


def test_connect_remaining_and_identity_mismatch(tmp_path, monkeypatch):
    with FakeModalServer(tmp_path) as srv:
        toml = srv.configure_in_process(monkeypatch, tmp_path)

        async def scenario():
            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(
                    _route("primary", "owner"), stack, config_path=toml
                )
                assert await acct.remaining() == Decimal("25.19")

            # Workspace identity mismatch -> exit 77 and client still closed cleanly
            async with AsyncExitStack() as stack:
                with pytest.raises(Failure, match="differs from enrollment") as err:
                    await ModalAccount.connect(
                        _route("primary", "wrong-name"), stack, config_path=toml
                    )
                assert err.value.code == 77

            # Missing profile in .modal.toml -> exit 77
            async with AsyncExitStack() as stack:
                with pytest.raises(Failure, match="could not read profile") as err:
                    await ModalAccount.connect(
                        _route("nonexistent", "owner"), stack, config_path=toml
                    )
                assert err.value.code == 77

            # Invalid token credentials -> AuthError -> exit 77
            bad_toml = tmp_path / "bad.toml"
            bad_toml.write_text(
                f'[bad]\ntoken_id = "ak-nope"\ntoken_secret = "as-nope"\nserver_url = "{srv.server_url}"\n'
            )
            async with AsyncExitStack() as stack:
                with pytest.raises(Failure, match="could not verify") as err:
                    await ModalAccount.connect(
                        _route("bad", "owner"), stack, config_path=bad_toml
                    )
                assert err.value.code == 77

            # Transient network outage during connect -> exit 75
            srv.service.workspaces["owner"].lookup_error = (
                Status.UNAVAILABLE,
                "control plane restarting",
            )
            try:
                async with AsyncExitStack() as stack:
                    with pytest.raises(Failure, match="unreachable") as err:
                        await ModalAccount.connect(
                            _route("primary", "owner"), stack, config_path=toml
                        )
                    assert err.value.code == 75
            finally:
                srv.service.workspaces["owner"].lookup_error = None

            # Billing summary transient error (75) vs permission/anomaly error (77)
            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(
                    _route("primary", "owner"), stack, config_path=toml
                )
                srv.service.workspaces["owner"].billing_error = (
                    Status.UNAVAILABLE,
                    "billing timeout",
                )
                with pytest.raises(Failure) as err:
                    await acct.remaining()
                assert err.value.code == 75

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


def test_submit_inline_blob_speech_and_refusals(tmp_path, monkeypatch):
    with FakeModalServer(tmp_path) as srv:
        toml = srv.configure_in_process(monkeypatch, tmp_path)
        ocr_req = Request(protocol=1, digest="1" * 64, kind="image", pages=(1,))
        sp_req = Request(
            protocol=1, digest="2" * 64, kind="speech", pages=(1,), lang="es"
        )

        async def scenario():
            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(
                    _route("primary", "owner"), stack, config_path=toml
                )
                # Inline OCR
                c1 = await acct.submit(ocr_req, b"small-img")
                r1 = await acct.fetch(c1)
                assert (
                    isinstance(r1, dict) and r1["provenance"]["app"] == "transcribe-v1"
                )
                assert srv.service.calls[c1].worker == "OCR"
                assert srv.service.calls[c1].blob_backed is False

                # Speech worker lookup + large blob-backed payload (>8 KiB when loopback is up)
                big_pcm = b"\x01\x00" * 16000  # 32 KiB
                c2 = await acct.submit(sp_req, big_pcm)
                r2 = await acct.fetch(c2)
                assert isinstance(r2, dict) and r2["language"] == "es"
                assert srv.service.calls[c2].worker == "Speech"
                if srv.blobs.base_url is not None:
                    assert srv.service.calls[c2].blob_backed is True
                    assert len(srv.blobs.uploads) >= 1

                # Missing worker deployment -> NotSubmitted(75)
                srv.service.workspaces["owner"].apps.clear()
                with pytest.raises(NotSubmitted) as err:
                    await acct.submit(ocr_req, b"x")
                assert err.value.code == 75
                srv.service.workspaces["owner"].apps[("transcribe-v1", "main")] = {
                    "OCR",
                    "Speech",
                }

                # Submit error classifications over real gRPC
                for status, msg, code in [
                    (Status.RESOURCE_EXHAUSTED, "quota exceeded", 75),
                    (Status.PERMISSION_DENIED, "forbidden", 77),
                    (Status.INVALID_ARGUMENT, "bad input", 1),
                    (Status.FAILED_PRECONDITION, QUEUE_FULL_MESSAGE, 75),
                ]:
                    srv.service.workspaces["owner"].submit_error = (status, msg)
                    with pytest.raises(NotSubmitted) as err:
                        await acct.submit(ocr_req, b"x")
                    assert err.value.code == code
                srv.service.workspaces["owner"].submit_error = None

                # Blob PUT failure before FunctionMap -> NotSubmitted(75) with 0 accepted calls
                if srv.blobs.base_url is not None:
                    before = len(srv.service.accepted)
                    srv.blobs.fail_put = True
                    with pytest.raises(NotSubmitted) as err:
                        await acct.submit(sp_req, big_pcm)
                    assert err.value.code == 75
                    assert len(srv.service.accepted) == before
                    srv.blobs.fail_put = False

                # Accept-then-drop-reply -> NOT NotSubmitted (ambiguous!)
                before = len(srv.service.accepted)
                srv.service.workspaces["owner"].accept_then_drop = True
                with pytest.raises(Exception) as err:
                    await acct.submit(ocr_req, b"accepted-then-dropped")
                assert not isinstance(err.value, NotSubmitted)
                assert len(srv.service.accepted) == before + 1
                srv.service.workspaces["owner"].accept_then_drop = False

        asyncio.run(scenario())


def test_fetch_real_sdk_result_and_error_classification(tmp_path, monkeypatch):
    with FakeModalServer(tmp_path) as srv:
        toml = srv.configure_in_process(monkeypatch, tmp_path)
        req = Request(protocol=1, digest="3" * 64, kind="image", pages=(1,))

        async def scenario():
            async with AsyncExitStack() as stack:
                owner = await ModalAccount.connect(
                    _route("primary", "owner"), stack, config_path=toml
                )
                alt = await ModalAccount.connect(
                    _route("alt", "alt"), stack, config_path=toml
                )

                # Cross-workspace fetch fails with NOT_FOUND -> TerminalFailure
                cid = await owner.submit(req, b"isolated")
                with pytest.raises(TerminalFailure, match="NotFoundError"):
                    await alt.fetch(cid)

                # Timeout / internal failure / terminated -> TerminalFailure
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

                # Pickled remote user exception WITHOUT serialized_tb -> TerminalFailure!
                c_user = await owner.submit(req, b"user-exc")
                srv.service.calls[c_user].generic_result = api_pb2.GenericResult(
                    status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE,
                    data=serialize(RuntimeError("CUDA OOM on worker")),
                    exception="RuntimeError: CUDA OOM on worker",
                )
                with pytest.raises(TerminalFailure, match="RuntimeError"):
                    await owner.fetch(c_user)

                # Pickled InputCancellation (BaseException) -> TerminalFailure!
                c_cancel = await owner.submit(req, b"cancel-exc")
                srv.service.calls[c_cancel].generic_result = api_pb2.GenericResult(
                    status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE,
                    data=serialize(modal.exception.InputCancellation()),
                    exception="InputCancellation",
                )
                with pytest.raises(TerminalFailure, match="cancelled"):
                    await owner.fetch(c_cancel)

                # Transient gRPC UNAVAILABLE during fetch -> NOT TerminalFailure (retrievable!)
                c_trans = await owner.submit(req, b"transient")
                srv.service.calls[c_trans].fetch_error = (
                    Status.UNAVAILABLE,
                    "temporary network drop",
                )
                with pytest.raises(Exception) as err:
                    await owner.fetch(c_trans)
                assert not isinstance(err.value, TerminalFailure)
                # Clearing transient fault retrieves the same call cleanly!
                srv.service.calls[c_trans].fetch_error = None
                recovered = await owner.fetch(c_trans)
                assert (
                    isinstance(recovered, dict)
                    and recovered["provenance"]["app"] == "transcribe-v1"
                )

        asyncio.run(scenario())


def test_local_deserialization_execution_error_is_not_terminal():
    # Modal raises ExecutionError(cause=ModuleNotFoundError) on local deserialization mismatch;
    # preserving the receipt prevents duplicate GPU billing.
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


def test_process_result_remote_exception_without_traceback_classified_terminal():
    res = api_pb2.GenericResult(
        status=api_pb2.GenericResult.GENERIC_STATUS_FAILURE,
        data=serialize(ValueError("bad worker state")),
        exception="ValueError: bad worker state",
    )
    with pytest.raises(ValueError) as caught:
        asyncio.run(_process_result(res, api_pb2.DATA_FORMAT_PICKLE, stub=None))
    classified = classify_fetch("fc-proc", caught.value)
    assert isinstance(classified, TerminalFailure)


def test_workspace_spec_supports_custom_app_names(tmp_path, monkeypatch):
    spec = WorkspaceSpec(
        name="staging",
        token_id="ak-st",
        token_secret="as-st",
        apps={("transcribe-rc1", "main"): {"OCR"}},
    )
    with FakeModalServer(tmp_path, workspaces=[spec]) as srv:
        toml = srv.configure_in_process(monkeypatch, tmp_path)
        req = Request(protocol=1, digest="4" * 64, kind="image", pages=(1,))

        async def scenario():
            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(
                    _route("staging", "staging"),
                    stack,
                    config_path=toml,
                    app_name="transcribe-rc1",
                )
                cid = await acct.submit(req, b"rc")
                assert srv.service.calls[cid].app_name == "transcribe-rc1"

        asyncio.run(scenario())


def test_submit_caches_hydrated_cls_evicts_on_not_found_and_clears_on_close(
    tmp_path, monkeypatch
):
    with FakeModalServer(tmp_path) as srv:
        toml = srv.configure_in_process(monkeypatch, tmp_path)
        ocr_req = Request(
            protocol=1, digest="5" * 64, kind="pdf", pages=(1, 2, 3, 4, 5)
        )
        sp_req = Request(protocol=1, digest="6" * 64, kind="speech", pages=(1,))

        async def scenario():
            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(
                    _route("primary", "owner"), stack, config_path=toml
                )
                # Concurrent + sequential OCR submits trigger only 1 ClassGet RPC
                cids = await asyncio.gather(
                    *(acct.submit(ocr_req, f"page-{i}".encode()) for i in range(4))
                )
                c5 = await acct.submit(ocr_req, b"page-4")
                assert len({*cids, c5}) == 5
                assert len(srv.service.class_lookups) == 1

                # Speech caches independently (1 additional ClassGet)
                await acct.submit(sp_req, b"audio-1")
                await acct.submit(sp_req, b"audio-2")
                assert len(srv.service.class_lookups) == 2

                # Removing OCR mid-session fails with NotSubmitted(75) and evicts OCR only
                srv.service.workspaces["owner"].apps[("transcribe-v1", "main")].discard(
                    "OCR"
                )
                with pytest.raises(NotSubmitted) as err:
                    await acct.submit(ocr_req, b"gone")
                assert err.value.code == 75
                assert len(srv.service.class_lookups) == 2
                # Speech handle remains cached and usable
                await acct.submit(sp_req, b"audio-3")
                assert len(srv.service.class_lookups) == 2

                # Restoring OCR re-hydrates once and caches the new handle
                srv.service.workspaces["owner"].apps[("transcribe-v1", "main")].add(
                    "OCR"
                )
                await acct.submit(ocr_req, b"restored-1")
                await acct.submit(ocr_req, b"restored-2")
                assert len(srv.service.class_lookups) == 3

            # Closing the account via lifetime teardown clears cached handles
            assert acct._workers == {}

        asyncio.run(scenario())
