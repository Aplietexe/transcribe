"""transcribe-v1 GPU workers: Chandra OCR 2 on vLLM and WhisperX large-v3, one L4 each.

    modal deploy workers/app.py

`OCR().recognize` and `Speech().recognize` take one unit, {"data": bytes, "lang": str}.
OCR reads a PNG with lang "auto". Speech reads a whole recording as s16le mono 16 kHz
PCM with lang "auto", "es" or "en". Each returns a dict that validates as
transcribe.model.Layout or transcribe.model.Speech, with times in seconds from the first
sample, or {"error": str} when that unit can never be recognized. A raised exception is
a worker failure, not a verdict on the unit. Logs carry digests, sizes and timings, never
text or media.
"""

import hashlib
import io
import json
import math
import time
import urllib.request
import uuid
import zipfile
from pathlib import Path
from typing import Any, NamedTuple, TypedDict

import modal

APP = "transcribe-v1"
OCR_MODEL = "datalab-to/chandra-ocr-2"
OCR_REVISION = "af93b47dba1b47b6640c86ccf487ed2260ab9a09"
ASR_MODEL = "Systran/faster-whisper-large-v3"
ASR_REVISION = "edaa852ec7e145841d8ffdb056a99866b5f0a478"
OCR_ID = f"{OCR_MODEL}@{OCR_REVISION}"
ASR_ID = f"{ASR_MODEL}@{ASR_REVISION}"
OCR_SETTINGS = "pdfium-300dpi/rgb/chandra0.2.0/layout/vllm0.25.1/bf16/12384"
SPEECH_SETTINGS = (
    "pcm16/16k/mono/whisperx3.8.6/large-v3/fp16/16/align-en-7a889657-es-272a92b1"
)
SPEECH_BATCH = 16


class Aligner(NamedTuple):
    bundle: str  # torchaudio 2.8.0 pipeline
    checkpoint: str
    sha256: str
    punkt: str


ALIGNERS = {
    "en": Aligner(
        "WAV2VEC2_ASR_LARGE_LV60K_960H",
        "wav2vec2_fairseq_large_lv60k_asr_ls960.pth",
        "7a88965716fbd598a595209bf45c1210a18a6935cfb0cf53527fc986c5543ac7",
        "english",
    ),
    "es": Aligner(
        "VOXPOPULI_ASR_BASE_10K_ES",
        "wav2vec2_voxpopuli_base_10k_asr_es.pt",
        "272a92b156b78e697e6c7cf7c64f274250a36d0047440e27a895a377d3af818f",
        "spanish",
    ),
}
PUNKT_URL = (
    "https://raw.githubusercontent.com/nltk/nltk_data/"
    "4f15a3d89eefe9748ec1c05be495d91289197155/packages/tokenizers/punkt_tab.zip"
)
PUNKT_SHA256 = "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"
# nvidia/cuda:12.9.1-devel-ubuntu24.04 and 12.4.1-cudnn-runtime-ubuntu22.04
CUDA_DEVEL = "nvidia/cuda@sha256:020bc241a628776338f4d4053fed4c38f6f7f3d7eb5919fecb8de313bb8ba47c"
CUDA_RUNTIME = "nvidia/cuda@sha256:2fcc4280646484290cc50dce5e65f388dd04352b07cbe89a635703bd1f9aedb6"
UV = "0.11.2"

OCR_BATCH = 4
OCR_WAIT_MS = 1500
OCR_SCALEDOWN_WINDOW = 180
SPEECH_SCALEDOWN_WINDOW = 60
MAX_TOKENS = 12384
RETRIES = 1
SAMPLE_RATE = 16000
DETECT_INITIAL_SECONDS = 60
DETECT_WINDOW_SECONDS = 240
DETECT_OVERLAP_SECONDS = 5

HERE = Path(__file__).resolve().parent
OCR_DIR = Path("/models/chandra-ocr-2")
ASR_DIR = Path("/models/faster-whisper-large-v3")
ALIGN_DIR = Path("/models/aligners")
NLTK_DIR = Path("/usr/share/nltk_data")


class Rejected(Exception):
    """The unit itself can never be recognized."""


class Completion(NamedTuple):
    text: str
    tokens: int
    finish: str | None


def emit(event: dict) -> None:
    print(json.dumps(event, separators=(",", ":")), flush=True)


def fingerprint(unit) -> tuple[str, dict]:
    data = unit.get("data") if isinstance(unit, dict) else None
    if not isinstance(data, bytes):
        return "", {}
    digest = hashlib.sha256(data).hexdigest()
    return digest, {"sha256": digest[:16], "bytes": len(data)}


def checked(unit, langs: tuple[str, ...]) -> tuple[bytes, str]:
    if not isinstance(unit, dict) or set(unit) != {"data", "lang"}:
        raise Rejected("a unit is a dict with exactly the keys 'data' and 'lang'")
    data, lang = unit["data"], unit["lang"]
    if not isinstance(data, bytes):
        raise Rejected("'data' must be bytes")
    if lang not in langs:
        raise Rejected(f"lang must be one of: {', '.join(langs)}")
    return data, lang


def decode_png(data: bytes):
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
            if image.mode == "RGB":
                image.load()
                return image
            return image.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise Rejected(f"not a readable PNG image: {error}") from None


def read_pages(units: list, prepare, generate, looping, context: dict) -> list[dict]:
    """Recognize one dynamic batch of pages: one reply per unit, in order."""
    started = time.monotonic()
    replies: list[dict] = []
    notes: list[dict] = []
    pages = {}
    for i, unit in enumerate(units):
        digest, unit_note = fingerprint(unit)
        notes.append(unit_note)
        try:
            data, _ = checked(unit, ("auto",))
            image = decode_png(data)
            prepared = prepare(image)
        except (Rejected, ValueError) as error:
            replies.append({"error": str(error)})
            notes[i]["error"] = str(error)
            continue
        size = {"width": image.width, "height": image.height}
        replies.append(
            {
                "html": "",
                **size,
                "warnings": [],
                "provenance": {
                    "app": APP,
                    "settings": OCR_SETTINGS,
                    "revision": OCR_ID,
                    "sha256": digest,
                    "input_id": str(context.get("first_input") or ""),
                },
            }
        )
        notes[i] |= size
        pages[i] = prepared
    order = list(pages)
    done = (
        dict(zip(order, generate([pages[i] for i in order], 0), strict=True))
        if order
        else {}
    )
    tries = dict.fromkeys(order, 0)
    repeating = {i: bool(looping(done[i].text)) for i in order}
    for attempt in range(1, RETRIES + 1):
        again = [i for i in order if repeating[i]]
        if not again:
            break
        done.update(
            zip(again, generate([pages[i] for i in again], attempt), strict=True)
        )
        tries.update(dict.fromkeys(again, attempt))
        for i in again:
            repeating[i] = bool(looping(done[i].text))
    for i in order:
        reply, completion = replies[i], done[i]
        reply["html"] = completion.text
        if repeating[i]:
            reply["warnings"].append("output still repeats after retry")
        if completion.finish == "length":
            reply["warnings"].append(f"output stopped at the {MAX_TOKENS}-token limit")
        if reply["warnings"] or completion.finish != "stop":
            replies[i] = {
                "error": "; ".join(reply["warnings"]) or "incomplete OCR output"
            }
        notes[i] |= {
            "tokens": completion.tokens,
            "finish": completion.finish,
            "retries": tries[i],
        }
    emit(
        {
            "event": "ocr_batch",
            **context,
            "size": len(units),
            "units": notes,
            "seconds": round(time.monotonic() - started, 3),
        }
    )
    return replies


def hear(unit, detect, transcribe, context: dict, cleanup=None) -> dict:
    """Recognize one recording. `detect` names the language of its first speech, or
    None without speech; `transcribe` returns aligned WhisperX segments."""
    started = time.monotonic()
    digest, unit_note = fingerprint(unit)
    note = {"event": "speech", **context, **unit_note}
    try:
        pcm, lang = checked(unit, ("auto", *ALIGNERS))
        if len(pcm) % 2:
            raise Rejected("PCM data must hold whole 16-bit samples")
        language = lang
        if lang == "auto":
            language = detect(pcm) if pcm else None
            if language is not None and language not in ALIGNERS:
                raise Rejected(f"unsupported language: {language}")
        reply = speech_reply(
            language, transcribe(pcm, language) if pcm and language else []
        )
        reply["provenance"] = {
            "app": APP,
            "settings": SPEECH_SETTINGS,
            "revision": ASR_ID,
            "sha256": digest,
            "input_id": str(context.get("input") or ""),
        }
        note |= {
            "lang": lang,
            "language": reply["language"],
            "audio_seconds": round(len(pcm) / 2 / SAMPLE_RATE, 3),
            "segments": len(reply["segments"]),
            "words": sum(len(s["words"]) for s in reply["segments"]),
        }
    except Rejected as error:
        reply = {"error": str(error)}
        note["error"] = str(error)
    finally:
        if cleanup is not None:
            cleanup()
    emit(note | {"seconds": round(time.monotonic() - started, 3)})
    return reply


def speech_reply(language: str | None, segments: list[dict]) -> dict:
    """Shape aligned WhisperX segments as a Speech dict of builtin types only."""
    result, untimed, dropped = [], 0, 0
    for segment in segments:
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        if not (finite(segment.get("start")) and finite(segment.get("end"))):
            dropped += 1
            continue
        words = []
        for word in segment.get("words") or []:
            if finite(word.get("start")) and finite(word.get("end")):
                timed = interval(word["start"], word["end"])
                words.append(timed | {"word": str(word["word"])})
            else:
                untimed += 1
        words.sort(key=lambda w: (w["start"], w["end"]))
        timed = interval(segment["start"], segment["end"])
        result.append(timed | {"text": text, "words": words})
    result.sort(key=lambda s: (s["start"], s["end"]))
    warnings = []
    if not result:
        warnings.append("no speech detected")
    if untimed:
        warnings.append(
            f"words without aligned times left out of the word list: {untimed}"
        )
    if dropped:
        warnings.append(f"segments without valid times omitted: {dropped}")
    return {"language": language, "segments": result, "warnings": warnings}


def finite(value) -> bool:
    return (
        value is not None
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def interval(start, end) -> dict:
    # Word times are interpolated separately, so an untimed word can end before it starts.
    start = max(0.0, round(float(start), 3))
    return {"start": start, "end": max(start, round(float(end), 3))}


def fetch(url: str, path: Path, sha256: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, path.open("wb") as out:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        raise RuntimeError(f"{url} has sha256 {digest.hexdigest()}, not {sha256}")


def bake_ocr() -> None:
    from huggingface_hub import snapshot_download  # ty: ignore[import-not-found]

    snapshot_download(OCR_MODEL, revision=OCR_REVISION, local_dir=OCR_DIR)


def bake_speech() -> None:
    import nltk  # ty: ignore[import-not-found]
    from huggingface_hub import snapshot_download  # ty: ignore[import-not-found]

    snapshot_download(ASR_MODEL, revision=ASR_REVISION, local_dir=ASR_DIR)
    for aligner in ALIGNERS.values():
        url = f"https://download.pytorch.org/torchaudio/models/{aligner.checkpoint}"
        fetch(url, ALIGN_DIR / aligner.checkpoint, aligner.sha256)
    archive = Path("/tmp/punkt_tab.zip")
    fetch(PUNKT_URL, archive, PUNKT_SHA256)
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(NLTK_DIR / "tokenizers")
    archive.unlink()
    for aligner in ALIGNERS.values():
        nltk.data.find(f"tokenizers/punkt_tab/{aligner.punkt}/")


BAKE_ENV: dict[str, str | None] = {
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "HF_XET_HIGH_PERFORMANCE": "1",
}
OFFLINE: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
}
ocr_image = (
    modal.Image.from_registry(CUDA_DEVEL, add_python="3.12")
    .apt_install("build-essential")
    .uv_sync(str(HERE / "ocr"), uv_version=UV)
    .run_function(bake_ocr, env=BAKE_ENV)
    .env(
        OFFLINE | {"VLLM_WORKER_MULTIPROC_METHOD": "spawn", "VLLM_NO_USAGE_STATS": "1"}
    )
)
speech_image = (
    modal.Image.from_registry(CUDA_RUNTIME, add_python="3.12")
    .apt_install("ffmpeg")
    .uv_sync(str(HERE / "speech"), uv_version=UV)
    .run_function(bake_speech, env=BAKE_ENV)
    .env(OFFLINE)
)


class _WorkerConfig(TypedDict):
    gpu: str
    cpu: int
    min_containers: int
    max_containers: int
    retries: int


WORKER: _WorkerConfig = {
    "gpu": "L4",
    "cpu": 4,
    "min_containers": 0,
    "max_containers": 1,
    "retries": 0,
}
app = modal.App(APP)


@app.cls(
    image=ocr_image,
    memory=24576,
    startup_timeout=900,
    timeout=1500,
    scaledown_window=OCR_SCALEDOWN_WINDOW,
    **WORKER,
)
class OCR:
    @modal.enter()
    def load(self):
        started = time.monotonic()
        import torch  # ty: ignore[import-not-found]
        from chandra.model.util import (  # ty: ignore[import-not-found]
            detect_repeat_token,
            scale_to_fit,
        )
        from chandra.prompts import PROMPT_MAPPING  # ty: ignore[import-not-found]
        from chandra.settings import settings  # ty: ignore[import-not-found]
        from PIL import Image
        from transformers import AutoProcessor  # ty: ignore[import-not-found]
        from vllm import LLM, SamplingParams  # ty: ignore[import-not-found]

        llm = LLM(
            model=str(OCR_DIR),
            dtype="bfloat16",
            gpu_memory_utilization=0.85,
            max_model_len=MAX_TOKENS + 8192,
            max_num_seqs=OCR_BATCH,
            limit_mm_per_prompt={"image": 1},
            enforce_eager=True,
            mm_processor_kwargs={"min_pixels": 3136, "max_pixels": 6291456},
            gdn_prefill_backend="triton",
            seed=0,
        )
        content = [
            {"type": "image"},
            {"type": "text", "text": PROMPT_MAPPING["ocr_layout"]},
        ]
        prompt = AutoProcessor.from_pretrained(str(OCR_DIR)).apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        def prepare(image):
            short = min(image.size)
            if short < settings.MIN_IMAGE_DIM:
                k = settings.MIN_IMAGE_DIM / short
                size = (int(image.width * k), int(image.height * k))
                image = image.resize(size, Image.Resampling.LANCZOS)
            return scale_to_fit(image)

        def generate(images, attempt):
            sampling = (
                SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, seed=0)
                if attempt == 0
                else SamplingParams(
                    temperature=min(0.2 * attempt, 0.8),
                    top_p=0.95,
                    max_tokens=MAX_TOKENS,
                    seed=attempt,
                )
            )
            requests = [
                {"prompt": prompt, "multi_modal_data": {"image": image}}
                for image in images
            ]
            outputs = llm.generate(requests, sampling, use_tqdm=False)
            firsts = [output.outputs[0] for output in outputs]
            return [
                Completion(c.text, len(c.token_ids), c.finish_reason) for c in firsts
            ]

        def looping(text):
            return detect_repeat_token(text) or (
                len(text) > 50 and detect_repeat_token(text, cut_from_end=50)
            )

        self.engine = prepare, generate, looping
        self.worker = uuid.uuid4().hex[:8]
        self.batches = 0
        emit(
            {
                "event": "ready",
                "worker": self.worker,
                "model": OCR_ID,
                "device": torch.cuda.get_device_name(),
                "seconds": round(time.monotonic() - started, 3),
            }
        )

    @modal.batched(max_batch_size=OCR_BATCH, wait_ms=OCR_WAIT_MS)
    def recognize(self, units: list[dict]) -> list[dict]:
        self.batches += 1
        context = {
            "worker": self.worker,
            "batch": self.batches,
            "first_input": modal.current_input_id(),
        }
        return read_pages(units, *self.engine, context)


@app.cls(
    image=speech_image,
    memory=12288,
    startup_timeout=600,
    timeout=1800,
    scaledown_window=SPEECH_SCALEDOWN_WINDOW,
    **WORKER,
)
class Speech:
    @modal.enter()
    def load(self):
        started = time.monotonic()
        import numpy as np  # ty: ignore[import-not-found]
        import torch  # ty: ignore[import-not-found]
        import whisperx  # ty: ignore[import-not-found]

        asr = whisperx.load_model(
            str(ASR_DIR), device="cuda", compute_type="float16", local_files_only=True
        )
        vad = asr.vad_model
        scale = np.float32(1.0 / 32768.0)
        self.aligners: dict[str, Any] = {}

        def get_aligner(language: str):
            loaded = self.aligners.get(language)
            if loaded is None:
                aligner = ALIGNERS[language]
                loaded = whisperx.load_align_model(
                    language,
                    "cuda",
                    model_name=aligner.bundle,
                    model_dir=str(ALIGN_DIR),
                )
                self.aligners[language] = loaded
            return loaded

        def samples(pcm):
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
            audio *= scale
            return audio

        def detect(pcm):
            total = len(pcm) // 2
            if total == 0:
                return None
            initial = DETECT_INITIAL_SECONDS * SAMPLE_RATE
            window = DETECT_WINDOW_SECONDS * SAMPLE_RATE
            overlap = DETECT_OVERLAP_SECONDS * SAMPLE_RATE
            pos = 0
            size = initial
            view = memoryview(pcm)
            try:
                while pos < total:
                    end = min(pos + size, total)
                    audio = samples(view[pos * 2 : end * 2])
                    try:
                        scores = vad(
                            {
                                "waveform": vad.preprocess_audio(audio),
                                "sample_rate": SAMPLE_RATE,
                            }
                        )
                        chunks = vad.merge_chunks(
                            scores,
                            30,
                            onset=asr._vad_params["vad_onset"],
                            offset=asr._vad_params["vad_offset"],
                        )
                        if chunks:
                            c_start = max(0, int(chunks[0]["start"] * SAMPLE_RATE))
                            c_end = min(len(audio), int(chunks[0]["end"] * SAMPLE_RATE))
                            if (
                                end < total
                                and c_end >= len(audio) - SAMPLE_RATE
                                and c_end - c_start < 30 * SAMPLE_RATE
                            ):
                                abs_start = pos + c_start
                                abs_end = min(total, abs_start + 30 * SAMPLE_RATE)
                                snippet = samples(view[abs_start * 2 : abs_end * 2])
                                try:
                                    return asr.detect_language(snippet)
                                finally:
                                    del snippet
                            return asr.detect_language(audio[c_start:c_end])
                    finally:
                        del audio
                    if end >= total:
                        return None
                    pos = max(pos + 1, end - overlap)
                    size = window
            finally:
                view.release()
            return None

        def transcribe(pcm, language):
            audio = samples(pcm)
            try:
                result = asr.transcribe(
                    audio, batch_size=SPEECH_BATCH, language=language
                )
                segments = result["segments"]
                if not segments:
                    return []
                model, metadata = get_aligner(language)
                aligned = whisperx.align(
                    segments,
                    model,
                    metadata,
                    audio,
                    "cuda",
                    return_char_alignments=False,
                )
                return aligned["segments"]
            finally:
                del audio

        def cleanup():
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self.engine = detect, transcribe
        self.cleanup = cleanup
        self.worker = uuid.uuid4().hex[:8]
        emit(
            {
                "event": "ready",
                "worker": self.worker,
                "model": ASR_ID,
                "aligners": {lang: a.bundle for lang, a in ALIGNERS.items()},
                "device": torch.cuda.get_device_name(),
                "seconds": round(time.monotonic() - started, 3),
            }
        )

    @modal.method()
    def recognize(self, unit: dict) -> dict:
        context = {"worker": self.worker, "input": modal.current_input_id()}
        return hear(unit, *self.engine, context, cleanup=self.cleanup)
