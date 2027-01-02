"""Chandra, a model that reads pages, inside vLLM.

Modal also runs this file while it builds the image. vLLM compiles for most of a minute when
it starts, and keeps the results in files that every worker then has.
"""

import asyncio
import io
import sys
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import uuid4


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


async def start(model: str) -> tuple[Any, Callable[[bytes], Awaitable[str | None]]]:
    """The engine, and what reads the picture of a page with it."""
    from chandra.input import load_image  # ty: ignore[import-not-found]
    from chandra.model.util import (  # ty: ignore[import-not-found]
        detect_repeat_token,
        scale_to_fit,
    )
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

    arguments = AsyncEngineArgs(
        model=model,
        dtype="bfloat16",
        max_model_len=settings.MAX_OUTPUT_TOKENS + 8192,
        max_num_seqs=128,
        max_num_batched_tokens=16384,
        kv_cache_memory_bytes=64 * 1024**3,
        enable_prefix_caching=False,
        mm_processor_cache_gb=0.0,
        limit_mm_per_prompt={"image": 1},
        mm_processor_kwargs={"min_pixels": 3136, "max_pixels": 3072 * 2048},
        mm_encoder_attn_backend="FLASHINFER",
        speculative_config={"method": "mtp", "num_speculative_tokens": 7},
        use_replayssm=True,
        worker_extension_cls="ocr_engine.Faster",
        enable_sleep_mode=True,
        seed=0,
    )
    engine = AsyncLLM.from_engine_args(arguments)
    await engine.collective_rpc("prepare", args=(model,))
    content = [
        {"type": "image"},
        {"type": "text", "text": PROMPT_MAPPING["ocr_layout"]},
    ]
    prompt = AutoProcessor.from_pretrained(model).apply_chat_template(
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

    def repeats(text: str) -> bool:
        return any(detect_repeat_token(text, cut_from_end=n) for n in (0, 50))

    async def read(data: bytes) -> str | None:
        page = await asyncio.to_thread(
            lambda: scale_to_fit(load_image(io.BytesIO(data)))
        )
        return await whole(
            lambda attempt: generate(page, attempt),
            repeats,
            settings.MAX_VLLM_RETRIES + 1,
        )

    # Several full pages at once, one of them a retry, so that the snapshot has the code and
    # the kernels for them.
    page, file = Image.new("RGB", (2048, 2560), "white"), io.BytesIO()
    page.save(file, "PNG")
    await asyncio.gather(*(read(file.getvalue()) for _ in range(3)), generate(page, 1))
    return engine, read


if __name__ == "__main__":
    asyncio.run(start(sys.argv[1]))[0].shutdown()
