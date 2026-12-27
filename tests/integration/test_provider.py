"""Real Modal 1.7.1 SDK integration tests against the local loopback gRPC server."""

import asyncio
import tomllib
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
from transcribe.billing import NotSubmitted, Router, TerminalFailure
from transcribe.config import Workspace
from transcribe.model import Failure, Request
from transcribe.provider import (
    QUEUE_FULL_MESSAGE,
    ModalAccount,
    ModalSession,
    classify_fetch,
)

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


def test_modal_session_concurrent_probing_single_toml_parse_and_cleanup(
    tmp_path, monkeypatch
):
    specs = [
        WorkspaceSpec(
            name=f"ws-{i:02d}",
            token_id=f"ak-{i:02d}",
            token_secret=f"as-{i:02d}",
            adjustments={
                "Credits": "-29.90000000" if i in (0, 6) else "-5.00000000",
                "Free Storage": "0",
                "Plan Cost": "0",
            },
            billed_cost="0.01" if i == 4 else "0E-8",
            lookup_error=(
                (Status.UNAUTHENTICATED, "bad token")
                if i == 2
                else (Status.UNAVAILABLE, "down")
                if i == 5
                else None
            ),
        )
        for i in range(12)
        if i != 1
    ]
    routes = [
        _route(
            f"ws-{i:02d}",
            "wrong-enrolled-name" if i == 3 else f"ws-{i:02d}",
        )
        for i in range(12)
    ]
    req = Request(protocol=1, digest="5" * 64, kind="image", pages=(1,))

    with FakeModalServer(tmp_path, workspaces=specs) as srv:
        toml = srv.configure_in_process(monkeypatch, tmp_path)
        toml_loads = 0
        real_load = tomllib.load

        def counting_load(fp):
            nonlocal toml_loads
            toml_loads += 1
            return real_load(fp)

        monkeypatch.setattr(tomllib, "load", counting_load)

        async def scenario():
            async with AsyncExitStack() as stack:
                session = ModalSession(stack, config_path=toml)
                router = Router(routes, session.connect, prober=session)
                name, acct = await router.choose(req)
                assert name == "ws-07"
                assert toml_loads == 1
                assert session._probe_channel_task is None
                assert len(session._accounts) == 1
                assert await acct.remaining() == Decimal("25.00")
                cid = await acct.submit(req, b"winner-img")
                res = await acct.fetch(cid)
                assert (
                    isinstance(res, dict)
                    and res["provenance"]["app"] == "transcribe-v1"
                )
            assert len(session._accounts) == 0

            # Abrupt mid-probe stream cancellation -> transient exit 75 (not 77) and clean teardown
            orig_lookup = srv.service.WorkspaceNameLookup

            async def dropping_lookup(stream):
                meta = stream.metadata or {}
                if meta.get("x-modal-token-id") == "ak-00":
                    await stream.cancel()
                    return
                await orig_lookup(stream)

            monkeypatch.setattr(srv.service, "WorkspaceNameLookup", dropping_lookup)
            async with AsyncExitStack() as stack:
                session = ModalSession(stack, config_path=toml)
                router = Router(
                    [_route("ws-00", "ws-00"), _route("ws-02", "ws-02")],
                    session.connect,
                    prober=session,
                )
                with pytest.raises(Failure) as err:
                    await router.choose(req)
                assert err.value.code == 75
                assert session._probe_channel_task is None
                assert len(session._accounts) == 0

        asyncio.run(scenario())


def test_slim_billing_skips_huge_breakdown_and_fails_closed(tmp_path, monkeypatch):
    huge = WorkspaceSpec(
        name="owner",
        token_id="ak-owner",
        token_secret="as-owner",
        metered_cost_breakdown={f"item-{i}": "0.00010000" for i in range(10000)},
    )
    with FakeModalServer(tmp_path, workspaces=[huge]) as srv:
        toml = srv.configure_in_process(monkeypatch, tmp_path)

        async def scenario():
            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(
                    _route("primary", "owner"), stack, config_path=toml
                )
                assert await acct.remaining() == Decimal("25.19")

                ws = srv.service.workspaces["owner"]
                # Present empty string for Plan Cost encodes zero (matches Modal SDK)
                ws.adjustments["Plan Cost"] = ""
                assert await acct.remaining() == Decimal("25.19")
                ws.adjustments["Plan Cost"] = "0"

                # Missing billed_cost (empty string), non-zero billed_cost, missing keys,
                # or malformed Decimal values must ALL fail closed with exit 77.
                for billed_cost, adjustments in (
                    ("", {"Credits": "-4.81", "Plan Cost": "0"}),
                    ("0.01", {"Credits": "-4.81", "Plan Cost": "0"}),
                    ("0", {"Plan Cost": "0"}),
                    ("0", {"Credits": "-4.81"}),
                    ("0", {"Credits": "-4.81", "Plan Cost": "0.01"}),
                    ("0", {"Credits": "not-a-number", "Plan Cost": "0"}),
                ):
                    ws.billed_cost = billed_cost
                    ws.adjustments = dict(adjustments)
                    with pytest.raises(Failure) as err:
                        await acct.remaining()
                    assert err.value.code == 77

        asyncio.run(scenario())


def test_submit_caches_hydrated_worker_and_evicts_on_not_found(tmp_path, monkeypatch):
    with FakeModalServer(tmp_path) as srv:
        toml = srv.configure_in_process(monkeypatch, tmp_path)
        ocr_req = Request(protocol=1, digest="6" * 64, kind="pdf", pages=(1, 2, 3, 4))
        sp_req = Request(protocol=1, digest="7" * 64, kind="speech", pages=(1,))

        async def scenario():
            async with AsyncExitStack() as stack:
                acct = await ModalAccount.connect(
                    _route("primary", "owner"), stack, config_path=toml
                )
                # Concurrent OCR submissions share a single hydration (1 ClassGet + 1 FunctionGet)
                cids = await asyncio.gather(
                    *(acct.submit(ocr_req, f"p-{i}".encode()) for i in range(6))
                )
                assert len(cids) == 6
                assert len(srv.service.class_lookups) == 1
                assert len(srv.service.function_lookups) == 1

                # Speech caches separately from OCR
                await acct.submit(sp_req, b"pcm-1")
                await acct.submit(sp_req, b"pcm-2")
                assert len(srv.service.class_lookups) == 2
                assert len(srv.service.function_lookups) == 2

                # Removing deployment mid-session fails with NotSubmitted(75) and evicts cache
                srv.service.workspaces["owner"].apps.clear()
                with pytest.raises(NotSubmitted) as err:
                    await acct.submit(ocr_req, b"gone")
                assert err.value.code == 75

                # Restoring deployment re-hydrates cleanly
                srv.service.workspaces["owner"].apps[("transcribe-v1", "main")] = {
                    "OCR",
                    "Speech",
                }
                await acct.submit(ocr_req, b"back")
                assert len(srv.service.class_lookups) == 3
                assert len(srv.service.function_lookups) == 3

        asyncio.run(scenario())


def test_connect_closes_client_immediately_on_verification_failure(
    tmp_path, monkeypatch
):
    from transcribe import provider as provider_mod

    with FakeModalServer(tmp_path) as srv:
        toml = srv.configure_in_process(monkeypatch, tmp_path)
        closed_clients: list[modal.Client] = []
        orig_close_safely = provider_mod._close_client_safely

        async def tracking_close(client: modal.Client) -> None:
            await orig_close_safely(client)
            closed_clients.append(client)

        monkeypatch.setattr(provider_mod, "_close_client_safely", tracking_close)

        async def scenario():
            async with AsyncExitStack() as stack:
                with pytest.raises(Failure, match="differs from enrollment") as err:
                    await ModalAccount.connect(
                        _route("primary", "wrong-name"), stack, config_path=toml
                    )
                assert err.value.code == 77
                assert len(closed_clients) == 1
                with pytest.raises(modal.exception.ClientClosed):
                    await modal.Workspace.from_context(
                        client=closed_clients[0]
                    ).hydrate.aio()

                srv.service.workspaces["owner"].lookup_error = (
                    Status.UNAVAILABLE,
                    "down",
                )
                try:
                    with pytest.raises(Failure) as err:
                        await ModalAccount.connect(
                            _route("primary", "owner"), stack, config_path=toml
                        )
                    assert err.value.code == 75
                    assert len(closed_clients) == 2
                    with pytest.raises(modal.exception.ClientClosed):
                        await modal.Workspace.from_context(
                            client=closed_clients[1]
                        ).hydrate.aio()
                finally:
                    srv.service.workspaces["owner"].lookup_error = None

        asyncio.run(scenario())
