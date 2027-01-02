"""What we change inside vLLM's GPU process to read pages faster."""

from collections.abc import Iterator, Sequence
from functools import cache
from pathlib import Path
from typing import Any

import torch  # ty: ignore[import-not-found]
import torch.nn.functional as F  # ty: ignore[import-not-found]
from safetensors import safe_open  # ty: ignore[import-not-found]
from vllm.model_executor.layers.mamba.gdn import (  # ty: ignore[import-not-found]
    qwen_gdn_linear_attn as recurrent,
)
from vllm.models.qwen3_5 import Qwen3_5MTP  # ty: ignore[import-not-found]
from vllm.v1.core.sched import utils as scheduler  # ty: ignore[import-not-found]

HERE = Path(__file__).resolve().parent
ROWS = 64  # of a 128-row state that one warp of the kernel reads
WORDS = 98304  # that the draft head may guess. Pages hardly use the other 150,000.
BF16, FP32, INT = torch.bfloat16, torch.float32, torch.int32
TYPES = [BF16, BF16, BF16, FP32, BF16, FP32, FP32, FP32, FP32, INT, INT, INT, INT, BF16]


@cache
def kernel(tokens: int, window: int, ring: int):
    sizes = {"TOKENS": tokens, "WINDOW": window, "RING": ring, "ROWS": ROWS}
    return torch.cuda._compile_kernel(
        (HERE / "state.cu").read_text(),
        "verify",
        nvcc_options=[f"-D{name}={size}" for name, size in sizes.items()],
    )


def verify(
    *inputs: torch.Tensor, max_query_len: int, logical_window: int, scale: float
) -> None:
    """Takes the place of vLLM's `gdn_replayssm_verify`, with the same arguments."""
    (qkv, decay, beta, _, _, state, d, k, g, start, used, slots, offsets, out) = inputs
    if (types := [x.dtype for x in inputs]) != TYPES:
        raise TypeError(f"the state kernel does not take {types}")
    heads, size = out.shape[-2:]
    steps = [
        x.stride(0) for x in (qkv, decay, beta, state, d, k, g, start, used, slots)
    ]
    kernel(max_query_len, logical_window, d.shape[2])(
        grid=((len(offsets) - 1) * heads * (size // ROWS), 1, 1),
        block=(32, 1, 1),
        args=[*inputs, *steps, scale],
    )


def guess(self, hidden_states: torch.Tensor, spec_step_idx: int = 0) -> torch.Tensor:
    return F.linear(hidden_states, self.lm_head.weight[:WORDS])


def repeats(tokens: Sequence[int], rule, check=scheduler.check_sequence_repetition):
    """vLLM asks after every token, and with a full batch the GPU waits for the answer.
    Text that goes on without end is still the same some tokens later."""
    return len(tokens) % rule.max_pattern_size == 0 and check(tokens, rule)


recurrent.gdn_replayssm_verify = verify
Qwen3_5MTP.compute_logits = guess
scheduler.check_sequence_repetition = repeats


def learned(model: Path) -> Iterator[tuple[str, torch.Tensor]]:
    """Chandra's draft head, which was that of its base model, with what it learned from
    Chandra's text. Chandra still checks every guess."""
    with (
        safe_open(model / "model.safetensors", "pt", "cuda") as before,
        safe_open(HERE / "draft.safetensors", "pt", "cuda") as change,
    ):
        for name in before.offset_keys():
            if name.startswith("mtp."):
                weight = before.get_tensor(name).float()
                if weight.ndim == 2:
                    up, down = (
                        change.get_tensor(f"{name}.{x}") for x in ("up", "down")
                    )
                    weight += up.float() @ down.float()
                else:
                    weight = change.get_tensor(name)
                yield name, weight.to(BF16)


class Faster:
    """Methods that vLLM adds to its worker."""

    def prepare(self: Any, model: str) -> None:
        self.get_draft_model().load_weights(learned(Path(model)))
        # vLLM does not compile these blocks when it captures its graphs in parts.
        for block in self.get_model().visual.blocks:
            block.forward = torch.compile(block.forward, dynamic=True)

    def free(self: Any) -> None:
        torch.cuda.empty_cache()
