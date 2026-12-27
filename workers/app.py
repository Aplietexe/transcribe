"""transcribe-v1 GPU workers: Chandra OCR 2 on vLLM and WhisperX large-v3, one L4 each.

`OCR().recognize` and `Speech().recognize` take one unit, {"data": bytes, "lang": str}.
OCR reads a PNG with lang "auto". Speech reads a whole recording as lossless 16 kHz mono
16-bit FLAC with lang "auto", "es" or "en". Successful replies include provenance
and a Layout or Speech result. Speech times are seconds from the first sample.
A rejected unit returns {"error": str}. Worker failures raise exceptions.
Logs carry digests, sizes and timings, never text or media.
"""

import hashlib
import io
import json
import math
import re
import subprocess
import time
import urllib.request
import uuid
import zipfile
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import NamedTuple, TypedDict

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
    "flac16/16k/mono/whisperx3.8.6/large-v3/fp16/16/align-en-7a889657-es-272a92b1"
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
OCR_MAX_PIXELS = 3072 * 2048
MAX_TOKENS = 12384
RETRIES = 1
SAMPLE_RATE = 16000
MAX_PCM_BYTES = 1024**3
CHUNK_SECONDS = 30
DETECT_INITIAL_SECONDS = 60
DETECT_WINDOW_SECONDS = 240
VAD_CONTEXT_SECONDS = 5
WORD = re.compile("[^ ]+")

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


def log_loaded(model: str, device: str, started: float) -> None:
    emit(
        {
            "event": "loaded",
            "model": model,
            "device": device,
            "seconds": round(time.monotonic() - started, 3),
        }
    )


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


def decode_audio(data: bytes) -> bytes:
    if not data.startswith(b"fLaC") or len(data) < 42:
        raise Rejected("expected a FLAC recording")
    # STREAMINFO packs rate, channels minus one, bit depth minus one and sample count.
    info = int.from_bytes(data[18:26])
    if info >> 36 != (SAMPLE_RATE << 8) | 15:
        raise Rejected("expected 16 kHz mono 16-bit FLAC")
    declared_pcm_bytes = 2 * (info & ((1 << 36) - 1))
    if not 0 < declared_pcm_bytes <= MAX_PCM_BYTES:
        raise Rejected("FLAC audio is empty or exceeds 1 GiB decoded")
    decode = "ffmpeg -nostdin -v error -xerror -err_detect +crccheck+explode"
    source = "-protocol_whitelist pipe -format_whitelist flac -f flac -i pipe:0"
    done = subprocess.run(
        [
            *decode.split(),
            *source.split(),
            "-noauto_conversion_filters",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-f",
            "s16le",
            "-fs",
            str(declared_pcm_bytes + 1),
            "pipe:1",
        ],
        input=data,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if done.returncode < 0:
        raise RuntimeError(f"FFmpeg terminated by signal {-done.returncode}")
    if done.returncode or len(done.stdout) != declared_pcm_bytes:
        raise Rejected("not a readable FLAC audio stream")
    return done.stdout


def read_pages(units: list, prepare, generate, looping, context: dict) -> list[dict]:
    """Recognize one dynamic batch of pages: one reply per unit, in order."""
    started = time.monotonic()
    replies: list[dict] = []
    notes: list[dict] = []
    pages = {}
    for i, unit in enumerate(units):
        digest, note = fingerprint(unit)
        notes.append(note)
        try:
            data, _ = checked(unit, ("auto",))
            image = decode_png(data)
            prepared = prepare(image)
        except (Rejected, ValueError) as error:
            replies.append({"error": str(error)})
            note["error"] = str(error)
            continue
        size = {"width": image.width, "height": image.height}
        replies.append(
            {
                **size,
                "warnings": [],
                "provenance": {
                    "app": APP,
                    "settings": OCR_SETTINGS,
                    "revision": OCR_ID,
                    "sha256": digest,
                },
            }
        )
        note.update(size)
        pages[i] = prepared
    pending = list(pages)
    for attempt in range(RETRIES + 1):
        if not pending:
            break
        completions = generate([pages[i] for i in pending], attempt)
        retry = []
        for i, completion in zip(pending, completions, strict=True):
            repeats = looping(completion.text)
            if repeats and attempt < RETRIES:
                retry.append(i)
                continue
            problems = []
            if repeats:
                problems.append("output still repeats after retry")
            if completion.finish == "length":
                problems.append(f"output stopped at the {MAX_TOKENS}-token limit")
            if problems or completion.finish != "stop":
                replies[i] = {"error": "; ".join(problems) or "incomplete OCR output"}
            else:
                replies[i]["html"] = completion.text
            notes[i] |= {
                "tokens": completion.tokens,
                "finish": completion.finish,
                "retries": attempt,
            }
        pending = retry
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


def token_frame_boundaries(
    emission, text: str, dictionary: dict[str, int]
) -> list[int]:
    import numpy as np  # ty: ignore[import-not-found]

    frames, classes = emission.shape
    labels = "".join(c.lower() for c in text).replace(" ", "|")
    if not labels or len(labels) > frames:
        return []
    tokens = np.array([dictionary.get(c, classes) for c in labels])
    # Both pinned torchaudio bundles put blank first. Unknowns score as the
    # best non-blank label at that frame, including for digits and punctuation.
    scores = emission.numpy()
    if classes in tokens:
        scores = np.column_stack((scores, scores[:, 1:].max(axis=1)))

    trellis = np.full((frames + 1, len(tokens) + 1), -np.inf, dtype=scores.dtype)
    trellis[0, 0] = 0
    trellis[1:, 0] = emission[:, 0].cumsum(0).numpy()
    for t, row in enumerate(scores):
        stay = trellis[t, 1:] + row[0]
        advance = trellis[t, :-1] + row[tokens]
        np.maximum(stay, advance, out=trellis[t + 1, 1:])

    return backtrack(trellis, scores, tokens)


def backtrack(trellis, scores, tokens) -> list[int]:
    j = len(tokens)
    end = max(range(len(trellis)), key=lambda t: trellis[t][j])
    boundaries = [end]
    for t in range(end - 1, -1, -1):
        row = trellis[t]
        stay = row[j] + scores[t][0]
        advance = row[j - 1] + scores[t][tokens[j - 1]]
        if advance > stay:
            boundaries.append(t)
            j -= 1
            if j == 0:
                return boundaries[::-1]
    return []


def timed_sentences(
    text: str, spans: Iterable[tuple[int, int]], times: list[float]
) -> list[dict]:
    sentences = []
    for start, end in spans:
        # WhisperX 3.8.6 includes Punkt's end index when grouping words.
        words = []
        for match in WORD.finditer(text, start, end + 1):
            word = match.group().strip()
            if word:
                words.append(
                    {
                        "word": word,
                        "start": times[match.start()],
                        "end": times[match.end()],
                    }
                )
        if words:
            sentences.append(
                {
                    "text": text[start:end],
                    "start": words[0]["start"],
                    "end": words[-1]["end"],
                    "words": words,
                }
            )
    return sentences


@cache
def sentence_splitter(language: str):
    from nltk.tokenize import PunktTokenizer  # ty: ignore[import-not-found]

    return PunktTokenizer(ALIGNERS[language].punkt)


def align_waveform(samples, text, model, dictionary) -> tuple[list[int], int]:
    import torch  # ty: ignore[import-not-found]

    waveform = torch.from_numpy(samples).unsqueeze(0)
    lengths = None
    if len(samples) < 400:
        lengths = torch.tensor([len(samples)], device="cuda")
        waveform = torch.nn.functional.pad(waveform, (0, 400 - len(samples)))
    with torch.inference_mode():
        logits, _ = model(waveform.to("cuda"), lengths=lengths)
        emission = torch.log_softmax(logits, dim=-1)[0].cpu()
    return token_frame_boundaries(emission, text, dictionary), len(emission)


def align_segments(segments, audio, model, metadata) -> list[dict]:
    splitter = sentence_splitter(metadata["language"])
    aligned = []
    for segment in segments:
        start, end = segment["start"], segment["end"]
        text = segment["text"].strip()
        samples = audio[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]
        if not text or not len(samples):
            aligned.append(segment)
            continue
        frames, count = align_waveform(samples, text, model, metadata["dictionary"])
        if not frames:
            aligned.append(segment)
            continue
        ratio = (end - start) / count
        times = [round(start + frame * ratio, 3) for frame in frames]
        sentences = timed_sentences(text, splitter.span_tokenize(text), times)
        aligned.extend(sentences or [segment])
    return aligned


def speech_handlers(asr, whisperx, samples):
    vad = asr.vad_model

    def first_chunk(audio, *, has_prefix):
        scores = vad(
            {"waveform": vad.preprocess_audio(audio), "sample_rate": SAMPLE_RATE}
        )
        if has_prefix:
            # PyAnnote uses five seconds of context. A cut sound can look like speech.
            first = scores.sliding_window.closest_frame(VAD_CONTEXT_SECONDS)
            scores.data[:first] = 0
        chunks = vad.merge_chunks(
            scores,
            CHUNK_SECONDS,
            onset=asr._vad_params["vad_onset"],
            offset=asr._vad_params["vad_offset"],
        )
        if not chunks:
            return None
        chunk = chunks[0]
        start = max(0, int(chunk["start"] * SAMPLE_RATE))
        end = min(len(audio), int(chunk["end"] * SAMPLE_RATE))
        return (start, end) if start < end else None

    def detect(pcm):
        view = memoryview(pcm).cast("h")
        offset = 0
        stop = DETECT_INITIAL_SECONDS * SAMPLE_RATE
        context = VAD_CONTEXT_SECONDS * SAMPLE_RATE
        lookahead = CHUNK_SECONDS * SAMPLE_RATE + context
        while offset < len(view):
            audio = samples(view[offset:stop])
            chunk = first_chunk(audio, has_prefix=offset > 0)
            if chunk:
                start, end = chunk
                if stop >= len(view) or start + lookahead <= len(audio):
                    return asr.detect_language(audio[start:end])
            if stop >= len(view):
                break
            offset = stop - lookahead - context
            stop = offset + DETECT_WINDOW_SECONDS * SAMPLE_RATE
        return None

    @cache
    def aligner(language):
        return whisperx.load_align_model(
            language,
            "cuda",
            model_name=ALIGNERS[language].bundle,
            model_dir=str(ALIGN_DIR),
        )

    def transcribe(pcm, language):
        audio = samples(pcm)
        result = asr.transcribe(audio, batch_size=SPEECH_BATCH, language=language)
        segments = result["segments"]
        if not segments:
            return []
        model, metadata = aligner(language)
        return align_segments(segments, audio, model, metadata)

    return detect, transcribe


def hear(unit, detect, transcribe, context: dict) -> dict:
    """Recognize one recording. `detect` names the language of its first speech, or
    None without speech; `transcribe` returns aligned WhisperX segments."""
    started = time.monotonic()
    digest, info = fingerprint(unit)
    note = {"event": "speech", **context, **info}
    try:
        data, lang = checked(unit, ("auto", *ALIGNERS))
        pcm = decode_audio(data)
        language = lang
        if lang == "auto":
            language = detect(pcm)
            if language is not None and language not in ALIGNERS:
                raise Rejected(f"unsupported language: {language}")
        segments = transcribe(pcm, language) if language else []
        reply = speech_reply(language, segments)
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
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def interval(start, end) -> dict:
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
        OFFLINE
        | {
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_NO_USAGE_STATS": "1",
            "VLLM_HOST_IP": "127.0.0.1",
        }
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
    enable_memory_snapshot: bool
    experimental_options: dict[str, bool]


WORKER: _WorkerConfig = {
    "gpu": "L4",
    "cpu": 4,
    "min_containers": 0,
    "max_containers": 1,
    "retries": 0,
    "enable_memory_snapshot": True,
    "experimental_options": {"enable_gpu_snapshot": True},
}
app = modal.App(APP)


@app.cls(
    image=ocr_image,
    memory=24576,
    startup_timeout=900,
    timeout=1500,
    scaledown_window=180,
    **WORKER,
)
class OCR:
    @modal.enter(snap=True)
    def load(self):
        started = time.monotonic()
        import torch  # ty: ignore[import-not-found]
        from chandra.model.util import (  # ty: ignore[import-not-found]
            detect_repeat_token,
            scale_to_fit,
        )
        from chandra.prompts import PROMPT_MAPPING  # ty: ignore[import-not-found]
        from chandra.settings import settings  # ty: ignore[import-not-found]
        from PIL import Image, ImageOps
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
            mm_processor_kwargs={"min_pixels": 3136, "max_pixels": OCR_MAX_PIXELS},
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

        def exceeds_processor_ratio(image):
            return max(image.size) > 200 * min(image.size)

        def prepare(image):
            if exceeds_processor_ratio(image):
                raise Rejected("OCR image exceeds the 200:1 aspect ratio limit")
            scale = min(
                settings.MIN_IMAGE_DIM / min(image.size),
                math.sqrt(OCR_MAX_PIXELS / (image.width * image.height)),
            )
            page = image
            if scale > 1:
                size = (int(image.width * scale), int(image.height * scale))
                page = image.resize(size, Image.Resampling.LANCZOS)
            fitted = scale_to_fit(page)
            if exceeds_processor_ratio(fitted):
                return ImageOps.contain(image, fitted.size, Image.Resampling.LANCZOS)
            return fitted

        def generate(images, attempt, max_tokens=MAX_TOKENS):
            sampling = SamplingParams(
                temperature=min(0.2 * attempt, 0.8),
                top_p=1.0 if attempt == 0 else 0.95,
                max_tokens=max_tokens,
                seed=attempt,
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

        with Image.new("RGB", (512, 512), "white") as page:
            generate([prepare(page)], 0, max_tokens=2)
        self.engine = prepare, generate, looping
        log_loaded(OCR_ID, torch.cuda.get_device_name(), started)

    @modal.enter()
    def ready(self):
        self.worker = uuid.uuid4().hex[:8]
        self.batches = 0
        emit({"event": "ready", "worker": self.worker, "model": OCR_ID})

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
    scaledown_window=60,
    **WORKER,
)
class Speech:
    @modal.enter(snap=True)
    def load(self):
        started = time.monotonic()
        import numpy as np  # ty: ignore[import-not-found]
        import torch  # ty: ignore[import-not-found]
        import whisperx  # ty: ignore[import-not-found]

        asr = whisperx.load_model(
            str(ASR_DIR), device="cuda", compute_type="float16", local_files_only=True
        )

        def samples(pcm):
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
            audio *= 1 / 32768
            return audio

        self.engine = speech_handlers(asr, whisperx, samples)
        log_loaded(ASR_ID, torch.cuda.get_device_name(), started)

    @modal.enter()
    def ready(self):
        self.worker = uuid.uuid4().hex[:8]
        emit({"event": "ready", "worker": self.worker, "model": ASR_ID})

    @modal.method()
    def recognize(self, unit: dict) -> dict:
        context = {"worker": self.worker, "input": modal.current_input_id()}
        return hear(unit, *self.engine, context)
