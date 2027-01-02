"""The models at Modal, each on a GPU of its own: Chandra for pages, WhisperX for speech.

A page comes as a Dict and the name of a picture in it, and a recording as {"data": in FLAC,
"lang": "en", "es" or None}. The reply is {"html": …}, {"sentences": […]} or {"error": why}.
"""

import asyncio
import os
import tempfile
from pathlib import Path

import modal
from modal.experimental import stop_fetching_inputs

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
IDLE = 5  # Seconds without a page, after which a worker for pages leaves.

CUDA_DEVEL = "nvidia/cuda:13.2.1-devel-ubuntu24.04@sha256:44a9504c6dfb50b1241464241b02a93871928f373de6f5a644cf5fe9f080aa63"
CUDA_RUNTIME = "nvidia/cuda@sha256:2fcc4280646484290cc50dce5e65f388dd04352b07cbe89a635703bd1f9aedb6"
HERE = Path(__file__).resolve().parent


def download(repository: str, revision: str) -> str:
    return f"hf download {repository} --revision {revision} --local-dir {MODELS}"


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
    .run_commands(download(*CHANDRA))
    .env(OFFLINE | VLLM)
    .add_local_dir(HERE / "ocr/engine", "/root", copy=True, ignore=["**/__pycache__"])
    .run_commands(f"python /root/reader.py {MODELS}", gpu="B200")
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
    gpu: str = "L4",
    cpu: int = 4,
    max_containers: int = 1,
):
    return app.cls(
        image=image,
        memory=memory,
        gpu=gpu,
        cpu=cpu,
        max_containers=max_containers,
        timeout=24 * 60 * 60,  # the longest that Modal allows
        enable_memory_snapshot=True,
        experimental_options={"enable_gpu_snapshot": True},
    )


@worker(
    ocr_image,
    memory=24576,
    gpu="B200",
    cpu=4,
    max_containers=OCR_CONTAINERS,
)
@modal.concurrent(max_inputs=OCR_CONCURRENCY + 1)  # One is for the empty call.
class OCR:
    @modal.enter(snap=True)
    async def load(self):
        import reader  # ty: ignore[import-not-found]

        self.engine, self.read = await reader.start(MODELS)
        # The cache of pages is empty now. Without it the snapshot is small and starts fast.
        refusal = await self.engine.checkpoint_prepare()
        state, error = await self.engine.checkpoint_state()
        if state != "prepared":
            raise RuntimeError(f"vLLM is not ready for a snapshot: {refusal or error}")
        await self.engine.collective_rpc("free")

    @modal.enter(snap=False)
    async def wake(self):
        await self.engine.checkpoint_restore()
        self.reading = 0
        self.leaving = asyncio.create_task(self.leave())

    async def leave(self) -> None:
        """Modal itself ends an idle worker after 23 to 59 seconds, which cost more than the
        page that came before them."""
        await asyncio.sleep(IDLE)
        if not self.reading:
            await stop_fetching_inputs.aio()

    def stay(self) -> None:
        self.leaving.cancel()
        self.leaving = asyncio.create_task(self.leave())

    @modal.exit()
    def end(self):
        os._exit(0)  # All replies are out. vLLM would take another six seconds to end.

    @modal.method()
    async def start(self) -> None:
        """An empty call, so that a worker starts while the first page is on its way."""
        self.stay()

    @modal.method()
    async def recognize(self, pages: modal.Dict, page: str) -> dict:
        self.reading += 1
        try:
            html = await self.read(await pages.get.aio(page))
        except Exception as error:
            # The client would take one of Modal's own for a failure to ask for the reply.
            raise RuntimeError(repr(error)) from error
        finally:
            self.reading -= 1
            self.stay()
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


@worker(speech_image, memory=12288)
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
