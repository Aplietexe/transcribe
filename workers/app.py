"""The models at Modal, each on a GPU of its own: Chandra for pages, WhisperX for speech.

A unit is {"data": a PNG picture or a FLAC recording, "lang": "en", "es" or None}. The reply
is {"html": …} for a page, {"sentences": […]} for a recording, or {"error": why}.
"""

import asyncio
import io
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import modal

from transcribe import OCR_CONCURRENCY, OCR_CONTAINERS, RECOGNIZER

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

CUDA_DEVEL = "nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:b7ae301dea2c162444795462ce17a05f6a516e5a75944b57af5b88540a1a2266"
CUDA_RUNTIME = "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04@sha256:2fcc4280646484290cc50dce5e65f388dd04352b07cbe89a635703bd1f9aedb6"
HERE = Path(__file__).resolve().parent


def download(repository: str, revision: str) -> str:
    return f"hf download {repository} --revision {revision} --local-dir {MODELS}"


OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "DO_NOT_TRACK": "1"}
VLLM = {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_HOST_IP": "127.0.0.1",
    "VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
}
ocr_image = (
    modal.Image.from_registry(CUDA_DEVEL, add_python="3.12")
    .apt_install("build-essential")
    .uv_sync(str(HERE / "ocr"), uv_version="0.11.2")
    .run_commands(download(*CHANDRA))
    .env(OFFLINE | VLLM)
    .add_local_python_source("transcribe")
)
speech_image = (
    modal.Image.from_registry(CUDA_RUNTIME, add_python="3.12")
    .apt_install("ffmpeg")
    .uv_sync(str(HERE / "speech"), uv_version="0.11.2")
    .run_commands(
        download(*WHISPER),
        "python -c 'import nltk; nltk.download("
        '"punkt_tab", "/usr/share/nltk_data", raise_on_error=True)\'',
        *(
            f"python -c 'import whisperx; whisperx.load_align_model("
            f'"{lang}", "cpu", model_name="{name}", model_dir="{MODELS}")\''
            for lang, name in ALIGNERS.items()
        ),
    )
    .env(OFFLINE)
    .add_local_python_source("transcribe")
)
app = modal.App(RECOGNIZER)


def worker(
    image: modal.Image,
    memory: int,
    scaledown_window: int,
    gpu: str = "L4",
    cpu: int = 4,
    max_containers: int = 1,
):
    return app.cls(
        image=image,
        memory=memory,
        scaledown_window=scaledown_window,
        gpu=gpu,
        cpu=cpu,
        max_containers=max_containers,
        timeout=24 * 60 * 60,  # the longest that Modal allows
        enable_memory_snapshot=True,
        experimental_options={"enable_gpu_snapshot": True},
    )


async def whole(
    generate: Callable[[int], Awaitable[Any]],
    repeats: Callable[[str], bool],
    tries: int,
) -> str | None:
    """A text that the model ended itself, if there is one. This is Chandra's own rule,
    because the model can go on without end about a simple drawing."""
    ended: list[str] = []
    for attempt in range(tries):
        written = await generate(attempt)
        if written.finish_reason == "stop":
            ended.append(written.text)
            # A row of dots or an empty table also looks like a repetition.
            if len(ended) == 2 or not repeats(written.text):
                break
    return ended[-1] if ended else None


@worker(
    ocr_image,
    memory=12288,
    scaledown_window=20,
    gpu="RTX-PRO-6000",
    cpu=2,
    max_containers=OCR_CONTAINERS,
)
@modal.concurrent(max_inputs=OCR_CONCURRENCY)
class OCR:
    @modal.enter(snap=True)
    async def load(self):
        from chandra.prompts import PROMPT_MAPPING  # ty: ignore[import-not-found]
        from chandra.settings import settings  # ty: ignore[import-not-found]
        from PIL import Image
        from transformers import AutoProcessor  # ty: ignore[import-not-found]
        from vllm import SamplingParams  # ty: ignore[import-not-found]
        from vllm.engine.arg_utils import AsyncEngineArgs  # ty: ignore[import-not-found]
        from vllm.sampling_params import (  # ty: ignore[import-not-found]
            RepetitionDetectionParams,
            RequestOutputKind,
        )
        from vllm.v1.engine.async_llm import AsyncLLM  # ty: ignore[import-not-found]

        # Cap KV cache at 16 GiB so the GPU snapshot stays small.
        arguments = AsyncEngineArgs(
            model=MODELS,
            dtype="bfloat16",
            max_model_len=settings.MAX_OUTPUT_TOKENS + 8192,
            max_num_seqs=OCR_CONCURRENCY,
            max_num_batched_tokens=16384,
            kv_cache_memory_bytes=16 * 1024**3,
            enable_prefix_caching=False,
            mm_processor_cache_gb=0.0,
            limit_mm_per_prompt={"image": 1},
            mm_processor_kwargs={"min_pixels": 3136, "max_pixels": 3072 * 2048},
            quantization="mxfp8",
            quantization_config={"ignore": ["*lm_head*"]},
            kv_cache_dtype="fp8",
            mamba_ssm_cache_dtype="bfloat16",
            mm_encoder_attn_backend="FLASHINFER",
            compilation_config={
                "mode": 3,
                "compile_mm_encoder": True,
                "cudagraph_mm_encoder": False,
            },
            speculative_config={
                "method": "mtp",
                "num_speculative_tokens": 2,
                "draft_lm_head_quantization": "nvfp4",
            },
            seed=0,
        )
        engine = AsyncLLM.from_engine_args(arguments)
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

        async def generate(page, attempt: int):
            sampling = SamplingParams(
                temperature=min(0.2 * attempt, 0.8),
                top_p=0.95 if attempt else 1.0,
                max_tokens=settings.MAX_OUTPUT_TOKENS,
                seed=attempt,
                # Ends a try when the model only repeats itself, so that the other pages do not
                # wait. The last try goes on, for a page that is like that, as an empty form.
                repetition_detection=RepetitionDetectionParams(
                    max_pattern_size=128, min_count=20
                )
                if attempt < settings.MAX_VLLM_RETRIES
                else None,
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            request = {"prompt": prompt, "multi_modal_data": {"image": page}}
            written = engine.generate(request, sampling, str(uuid4()))
            [last] = [page async for page in written]
            return last.outputs[0]

        self.generate = generate
        # Warm up on a full-page image so ViT/Triton/CuTeDSL kernels compile into the snapshot.
        await generate(Image.new("RGB", (2048, 2560), "white"), 0)

    @modal.method()
    async def recognize(self, unit: dict) -> dict:
        from chandra.input import load_image  # ty: ignore[import-not-found]
        from chandra.model.util import (  # ty: ignore[import-not-found]
            detect_repeat_token,
            scale_to_fit,
        )
        from chandra.settings import settings  # ty: ignore[import-not-found]

        page = await asyncio.to_thread(
            lambda: scale_to_fit(load_image(io.BytesIO(unit["data"])))
        )

        def repeats(text: str) -> bool:
            return any(detect_repeat_token(text, cut_from_end=n) for n in (0, 50))

        html = await whole(
            lambda attempt: self.generate(page, attempt),
            repeats,
            settings.MAX_VLLM_RETRIES + 1,
        )
        if html is None:
            return {"error": "the model went on without end"}
        return {"html": html}


class Ending:
    """Whisper, but where it repeats itself without end, it listens again without repeating."""

    def __init__(self, whisper):
        self.whisper = whisper

    def __getattr__(self, name: str):
        return getattr(self.whisper, name)

    def generate(self, sound, prompts: list, **options) -> list:
        def endless(piece) -> bool:
            # Whisper cuts a piece off at half of its maximum. Speech ends long before.
            return len(piece.sequences_ids[0]) >= options["max_length"] // 2

        said = self.whisper.generate(sound, prompts, **options)
        if any(map(endless, said)):
            options["no_repeat_ngram_size"] = 3
            again = self.whisper.generate(sound, prompts, **options)
            said = [b if endless(a) else a for a, b in zip(said, again, strict=True)]
            if any(map(endless, said)):
                raise RuntimeError("the model went on without end")
        return said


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
        self.model.model.model = Ending(self.model.model.model)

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
        self.model.tokenizer = None  # It keeps the language of work that failed.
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
