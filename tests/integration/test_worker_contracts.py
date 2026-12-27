"""Host-side cross-file worker contract, lockfile drift, and Modal SDK tripwire checks."""

import inspect
import tomllib
from pathlib import Path

import modal
import modal._functions
import modal.config

from transcribe import media, model, provider, wire
from transcribe.billing import TerminalFailure
from workers import app as workers

ROOT = Path(__file__).resolve().parents[2]


def _locked_version(lock_path: Path, package: str) -> str:
    data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    for pkg in data["package"]:
        if pkg["name"] == package:
            return str(pkg["version"])
    raise AssertionError(f"{package} not found in {lock_path}")


def test_settings_strings_match_worker_constants_and_locks():
    assert workers.APP == model.APP
    assert workers.OCR_ID == model.OCR
    assert workers.ASR_ID == model.ASR
    assert workers.OCR_SETTINGS == model.OCR_SETTINGS
    assert workers.SPEECH_SETTINGS == model.SPEECH_SETTINGS
    assert workers.MAX_PCM_BYTES == wire.MAX_MEDIA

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
        f"flac16/{workers.SAMPLE_RATE // 1000}k/mono/whisperx{whisperx_ver}/"
        f"large-v3/fp16/{workers.SPEECH_BATCH}/align-en-{en_sha}-es-{es_sha}"
    )
    assert model.SPEECH_SETTINGS == expected_speech


def test_modal_sdk_tripwires():
    fn_src = inspect.getsource(modal._functions)
    assert provider.QUEUE_FULL_MESSAGE in fn_src

    assert hasattr(modal.exception, "InputCancellation")
    assert issubclass(modal.exception.InputCancellation, BaseException)
    assert not issubclass(modal.exception.InputCancellation, Exception)
    error = modal.exception.FunctionCallError("worker failed")
    assert isinstance(provider.classify_fetch("fc-1", error), TerminalFailure)
    assert "max_throttle_wait" in modal.config._SETTINGS
