"""The models at Modal, each on a GPU of its own: Chandra for pages, WhisperX for speech.

A unit is {"data": a PNG picture or a FLAC recording, "lang": "en", "es" or None}. The reply
is {"html": …} for a page, {"sentences": […]} for a recording, or {"error": why}.
"""

import io
import tempfile
from collections.abc import Callable
from pathlib import Path

import modal

from transcribe import RECOGNIZER

CHANDRA = ("datalab-to/chandra-ocr-2", "af93b47dba1b47b6640c86ccf487ed2260ab9a09")
WHISPER = (
    "Systran/faster-whisper-large-v3",
    "edaa852ec7e145841d8ffdb056a99866b5f0a478",
)
ALIGNERS = {
    "en": "WAV2VEC2_ASR_LARGE_LV60K_960H",
    "es": "VOXPOPULI_ASR_BASE_10K_ES",
}
MODELS = "/models"
SENTENCES = "/usr/share/nltk_data"
PAGES_AT_ONCE = 4

# nvidia/cuda:12.9.1-devel-ubuntu24.04 and 12.4.1-cudnn-runtime-ubuntu22.04
CUDA_DEVEL = "nvidia/cuda@sha256:020bc241a628776338f4d4053fed4c38f6f7f3d7eb5919fecb8de313bb8ba47c"
CUDA_RUNTIME = "nvidia/cuda@sha256:2fcc4280646484290cc50dce5e65f388dd04352b07cbe89a635703bd1f9aedb6"
HERE = Path(__file__).resolve().parent


def fetch_chandra() -> None:
    from huggingface_hub import snapshot_download  # ty: ignore[import-not-found]

    snapshot_download(CHANDRA[0], revision=CHANDRA[1], local_dir=MODELS)


def fetch_whisper() -> None:
    import nltk  # ty: ignore[import-not-found]
    import whisperx  # ty: ignore[import-not-found]
    from huggingface_hub import snapshot_download  # ty: ignore[import-not-found]

    snapshot_download(WHISPER[0], revision=WHISPER[1], local_dir=MODELS)
    nltk.download("punkt_tab", download_dir=SENTENCES)
    for lang, name in ALIGNERS.items():
        whisperx.load_align_model(lang, "cpu", model_name=name, model_dir=MODELS)


OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "DO_NOT_TRACK": "1"}
VLLM = {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_HOST_IP": "127.0.0.1",
}
ocr_image = (
    modal.Image.from_registry(CUDA_DEVEL, add_python="3.12")
    .apt_install("build-essential")
    .uv_sync(str(HERE / "ocr"), uv_version="0.11.2")
    .run_function(fetch_chandra)
    .env(OFFLINE | VLLM)
    .add_local_python_source("transcribe")
)
speech_image = (
    modal.Image.from_registry(CUDA_RUNTIME, add_python="3.12")
    .apt_install("ffmpeg")
    .uv_sync(str(HERE / "speech"), uv_version="0.11.2")
    .run_function(fetch_whisper)
    .env(OFFLINE)
    .add_local_python_source("transcribe")
)
app = modal.App(RECOGNIZER)


def worker(image: modal.Image, memory: int, scaledown_window: int):
    return app.cls(
        image=image,
        memory=memory,
        scaledown_window=scaledown_window,
        gpu="L4",
        cpu=4,
        max_containers=1,
        timeout=24 * 60 * 60,  # the longest that Modal allows
        enable_memory_snapshot=True,
        experimental_options={"enable_gpu_snapshot": True},
    )


def read(pages: list, generate: Callable[[list, int], list[dict]]) -> list[dict]:
    """The reply for each page. A page that fails gets one more, less strict, try."""
    replies = generate(pages, 0)
    failed = [i for i, reply in enumerate(replies) if "error" in reply]
    if failed:
        second = generate([pages[i] for i in failed], 1)
        for i, reply in zip(failed, second, strict=True):
            replies[i] = reply
    return replies


@worker(ocr_image, memory=24576, scaledown_window=180)
class OCR:
    @modal.enter(snap=True)
    def load(self):
        from chandra.model.util import (  # ty: ignore[import-not-found]
            detect_repeat_token,
        )
        from chandra.prompts import PROMPT_MAPPING  # ty: ignore[import-not-found]
        from chandra.settings import settings  # ty: ignore[import-not-found]
        from PIL import Image
        from transformers import AutoProcessor  # ty: ignore[import-not-found]
        from vllm import LLM, SamplingParams  # ty: ignore[import-not-found]

        llm = LLM(
            model=MODELS,
            dtype="bfloat16",
            gpu_memory_utilization=0.85,
            max_model_len=settings.MAX_OUTPUT_TOKENS + 8192,
            max_num_seqs=PAGES_AT_ONCE,
            limit_mm_per_prompt={"image": 1},
            enforce_eager=True,
            mm_processor_kwargs={"min_pixels": 3136, "max_pixels": 3072 * 2048},
            gdn_prefill_backend="triton",
            seed=0,
        )
        content = [
            {"type": "image"},
            {"type": "text", "text": PROMPT_MAPPING["ocr_layout"]},
        ]
        prompt = AutoProcessor.from_pretrained(MODELS).apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        def reply(written) -> dict:
            text = written.text
            if detect_repeat_token(text) or detect_repeat_token(text, cut_from_end=50):
                return {"error": "the model repeated itself without end"}
            if written.finish_reason != "stop":
                return {"error": "the model did not finish the page"}
            return {"html": text}

        def generate(pages: list, attempt: int) -> list[dict]:
            sampling = SamplingParams(
                temperature=0.2 * attempt,
                top_p=0.95 if attempt else 1.0,
                max_tokens=settings.MAX_OUTPUT_TOKENS,
                seed=attempt,
            )
            requests = [
                {"prompt": prompt, "multi_modal_data": {"image": page}}
                for page in pages
            ]
            written = llm.generate(requests, sampling, use_tqdm=False)
            return [reply(page.outputs[0]) for page in written]

        self.generate = generate
        # The first page is slow. Read one now, so that it is part of the snapshot.
        generate([Image.new("RGB", (512, 512), "white")], 0)

    @modal.batched(max_batch_size=PAGES_AT_ONCE, wait_ms=1500)
    def recognize(self, units: list[dict]) -> list[dict]:
        from chandra.input import load_image  # ty: ignore[import-not-found]
        from chandra.model.util import scale_to_fit  # ty: ignore[import-not-found]

        pages = [scale_to_fit(load_image(io.BytesIO(unit["data"]))) for unit in units]
        return read(pages, self.generate)


@worker(speech_image, memory=12288, scaledown_window=60)
class Speech:
    @modal.enter(snap=True)
    def load(self):
        import whisperx  # ty: ignore[import-not-found]

        self.model = whisperx.load_model(MODELS, "cuda", compute_type="float16")
        self.aligners = {
            lang: whisperx.load_align_model(
                lang, "cuda", model_name=name, model_dir=MODELS
            )
            for lang, name in ALIGNERS.items()
        }
        merge, detect = self.model.vad_model.merge_chunks, self.model.detect_language
        spoken: list[dict] = []

        def remember(*args, **options):
            spoken[:] = merge(*args, **options)
            return list(spoken)

        def detect_in_speech(audio):
            # WhisperX looks at the first 30 seconds, even when nobody speaks in them.
            start = spoken[0]["start"] if spoken else 0
            return detect(audio[int(start * whisperx.audio.SAMPLE_RATE) :])

        self.model.vad_model.merge_chunks = remember
        self.model.detect_language = detect_in_speech

    @modal.method()
    def recognize(self, unit: dict) -> dict:
        import json

        import whisperx  # ty: ignore[import-not-found]

        with tempfile.NamedTemporaryFile() as file:
            file.write(unit["data"])
            file.flush()
            audio = whisperx.load_audio(file.name)
        heard = self.model.transcribe(audio, batch_size=16, language=unit["lang"])
        if not heard["segments"]:
            return {"sentences": []}
        lang = heard["language"]
        if lang not in ALIGNERS:
            why = (
                f"the language seems to be {lang!r}. If not, add --lang en or --lang es"
            )
            return {"error": why}
        model, about = self.aligners[lang]
        aligned = whisperx.align(heard["segments"], model, about, audio, "cuda")
        # The way through JSON leaves plain numbers, which need no NumPy on the other side.
        return {"sentences": json.loads(json.dumps(aligned["segments"]))}
