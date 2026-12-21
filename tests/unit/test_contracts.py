"""Cross-file contract, lockfile drift, SDK tripwire, and static safety checks."""

import ast
import importlib.util
import inspect
import tomllib
from pathlib import Path

import modal
import modal._functions
import modal._utils.function_utils
import modal.config

from transcribe import media, model, provider

ROOT = Path(__file__).resolve().parents[2]


def _load_workers():
    spec = importlib.util.spec_from_file_location(
        "transcribe_workers_contract", ROOT / "workers/app.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _locked_version(lock_path: Path, package: str) -> str:
    data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    for pkg in data["package"]:
        if pkg["name"] == package:
            return str(pkg["version"])
    raise AssertionError(f"{package} not found in {lock_path}")


def test_settings_strings_match_worker_constants_and_locks():
    workers = _load_workers()
    assert workers.APP == model.APP
    assert workers.OCR_ID == model.OCR
    assert workers.ASR_ID == model.ASR
    assert workers.OCR_SETTINGS == model.OCR_SETTINGS
    assert workers.SPEECH_SETTINGS == model.SPEECH_SETTINGS

    ocr_lock = ROOT / "workers/ocr/uv.lock"
    speech_lock = ROOT / "workers/speech/uv.lock"
    chandra_ver = _locked_version(ocr_lock, "chandra-ocr").split("+")[0]
    vllm_ver = _locked_version(ocr_lock, "vllm").split("+")[0]
    whisperx_ver = _locked_version(speech_lock, "whisperx").split("+")[0]

    expected_ocr = (
        f"pdfium-{media.DPI}dpi/rgb/chandra{chandra_ver}/layout/"
        f"vllm{vllm_ver}/bf16/{workers.MAX_TOKENS}"
    )
    assert model.OCR_SETTINGS == expected_ocr

    en_sha = workers.ALIGNERS["en"].sha256[:8]
    es_sha = workers.ALIGNERS["es"].sha256[:8]
    expected_speech = (
        f"pcm16/{workers.SAMPLE_RATE // 1000}k/mono/whisperx{whisperx_ver}/"
        f"large-v3/fp16/{workers.SPEECH_BATCH}/align-en-{en_sha}-es-{es_sha}"
    )
    assert model.SPEECH_SETTINGS == expected_speech


def test_modal_sdk_tripwires():
    fn_src = inspect.getsource(modal._functions)
    assert provider.QUEUE_FULL_MESSAGE in fn_src

    assert hasattr(modal.exception, "InputCancellation")
    assert issubclass(modal.exception.InputCancellation, BaseException)
    assert not issubclass(modal.exception.InputCancellation, Exception)
    for exc_name in (
        "ResourceExhaustedError",
        "AuthError",
        "PermissionDeniedError",
        "RequestSizeError",
        "InvalidError",
        "NotFoundError",
        "FunctionTimeoutError",
        "OutputExpiredError",
        "RemoteError",
        "InternalFailure",
        "ExecutionError",
        "DeserializationError",
        "FunctionCallError",
    ):
        assert hasattr(modal.exception, exc_name), exc_name

    assert hasattr(modal._utils.function_utils, "_process_result")
    assert "max_throttle_wait" in modal.config._SETTINGS


def test_all_failure_codes_in_source_are_valid_wire_codes():
    allowed = {1, 2, 75, 77}
    for path in sorted((ROOT / "src/transcribe").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else ""
            )
            if name not in {"Failure", "NotSubmitted", "TerminalFailure"}:
                continue
            code_node = None
            if len(node.args) >= 2:
                code_node = node.args[1]
            for kw in node.keywords:
                if kw.arg == "code":
                    code_node = kw.value
            if isinstance(code_node, ast.Constant) and isinstance(code_node.value, int):
                assert code_node.value in allowed, (
                    f"{path.name}:{node.lineno} uses undocumented code {code_node.value}"
                )
