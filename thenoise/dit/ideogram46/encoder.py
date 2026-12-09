"""Ideogram 4.6 text encoder — Qwen3-VL-8B read at thirteen layers, one user turn.

The conditioning is not the last hidden state: it is the hidden states of layers
``0, 3, 6 … 33`` and ``35``, interleaved per hidden dimension into one 53248-wide feature
(:meth:`Ideogram46TextEncoder.encode`). The thirteenth is the last layer's output *before*
the final RMSNorm, so every tap comes from a forward-pre-hook rather than
``output_hidden_states``, whose last entry is already normalised.

The assistant marker after the user turn is always emitted, an edit included: the DiT is
what removes it, by slicing the end of the sequence, when references arrive.
"""

from __future__ import annotations

import logging
from typing import Callable, List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from thenoise.utils.qwen_configs import QWEN3_VL_8B_INSTRUCT_CONFIG
from thenoise.utils.text_encoder import (
    IM_END,
    IM_START,
    QWEN25_TOKENIZER_CONFIG_DIR,
    QWEN3_VL_TOKENIZER_OVERRIDES,
    find_tokenizer_dir,
    load_qwen3_vl_model,
    load_qwen3_vl_tokenizer,
)

logger = logging.getLogger(__name__)

#: The layers whose hidden states condition the DiT, ascending, named by the layer that
#: produces them: every third one, plus the last. See :func:`attach_taps`.
TAP_LAYERS: Tuple[int, ...] = (*range(0, 34, 3), 35)

#: Width of the conditioning the DiT's ``context_in_dim`` expects.
CONTEXT_DIM = len(TAP_LAYERS) * QWEN3_VL_8B_INSTRUCT_CONFIG["text_config"]["hidden_size"]

PROMPT_TEMPLATE = IM_START + "user\n{}" + IM_END + "\n" + IM_START + "assistant\n"


def prompt_template(prompt: str) -> str:
    """The chat-wrapped prompt."""
    return PROMPT_TEMPLATE.format(prompt)


def attach_taps(language_model: nn.Module, layers: Sequence[int]) -> Callable[[], List[Tensor]]:
    """Read the named hidden states off ``language_model``; answer their collector.

    ``layers`` are named by the layer that *produces* each state, ascending: a
    forward-pre-hook on layer ``k`` sees layer ``k-1``'s output, and the highest layer's
    state — what the final norm is about to normalise — comes from a hook on the norm.

    The collector answers in the order named, clears what it handed out, and refuses if a
    pass missed a layer.
    """
    final = len(language_model.layers) - 1
    captured: List[Optional[Tensor]] = [None] * len(layers)

    def capture(index: int):
        def hook(_module: nn.Module, args: Tuple[Tensor, ...]) -> None:
            captured[index] = args[0]

        return hook

    for index, layer in enumerate(layers):
        source = language_model.norm if layer == final else language_model.layers[layer + 1]
        source.register_forward_pre_hook(capture(index))

    def collect() -> List[Tensor]:
        missing = [layer for index, layer in enumerate(layers) if captured[index] is None]
        if missing:
            raise RuntimeError(f"no hidden state captured from layers {missing}")
        states = [state for state in captured if state is not None]
        captured[:] = [None] * len(layers)
        return states

    return collect


class Ideogram46TextEncoder(nn.Module):
    """Qwen3-VL-8B prompt encoder: one prompt -> ``[1, L, CONTEXT_DIM]``."""

    def __init__(
        self, qwen: nn.Module, tokenizer, taps: Sequence[int] = TAP_LAYERS
    ) -> None:
        """``taps`` is a parameter so a shrunk Qwen3-VL can be hooked the same way."""
        super().__init__()
        self.qwen = qwen
        self.tokenizer = tokenizer
        self._collect = attach_taps(qwen.model.language_model, taps)

    @property
    def dtype(self) -> torch.dtype:
        return next(self.qwen.parameters()).dtype

    @property
    def device(self) -> torch.device:
        return next(self.qwen.parameters()).device

    def encode(self, prompt: str) -> Tensor:
        """Encode one prompt, every token of it conditioning. One prompt at a time brings
        no padding, so there is nothing for the DiT's mask to wall off.
        """
        encoded = self.tokenizer(prompt_template(prompt), add_special_tokens=False)
        input_ids = torch.as_tensor(
            encoded["input_ids"], dtype=torch.long, device=self.device
        ).view(1, -1)

        # ``.model`` is the bare Qwen3-VL, LM head out of the graph. References reach this
        # model as VAE latents, never as vision tokens, so the modality map is all text.
        self.qwen.model(
            input_ids=input_ids,
            mm_token_type_ids=torch.zeros_like(input_ids),
            use_cache=False,
        )
        # Interleaved, not concatenated: ``llm_cond_proj`` reads the taps adjacent for each
        # hidden dimension, layer index fastest, which is how both references build it
        # (permute to [B, L, H, taps] then reshape). A block-major cat is the same numbers
        # reordered, and reads to the DiT as a prompt being ignored.
        return torch.stack(self._collect(), dim=-1).flatten(2)

    def forward(self, prompt: str) -> Tensor:
        return self.encode(prompt)


def load_ideogram46_text_encoder(
    path: str,
    *,
    dtype: torch.dtype,
    device,
    tokenizer_dir: Optional[str] = None,
) -> Ideogram46TextEncoder:
    """Load the Qwen3-VL-8B conditioner for Ideogram 4.6.

    ``path`` is the same single-file checkpoint Qwen-Image 2.1 loads — official HF or
    ComfyUI layout, bf16 or int8-convrot — read here at thirteen layers instead of one.
    The tokenizer defaults to the vendored Qwen config directory, or to a ``tokenizer/``
    directory next to the checkpoint.
    """
    qwen = load_qwen3_vl_model(
        path, dtype=dtype, device=device, config=QWEN3_VL_8B_INSTRUCT_CONFIG
    )
    tokenizer_dir = tokenizer_dir or find_tokenizer_dir(path) or QWEN25_TOKENIZER_CONFIG_DIR
    tokenizer, _ = load_qwen3_vl_tokenizer(
        tokenizer_dir,
        max_length=QWEN3_VL_8B_INSTRUCT_CONFIG["text_config"]["max_position_embeddings"],
        overrides=QWEN3_VL_TOKENIZER_OVERRIDES,
    )
    logger.info("Loaded Ideogram 4.6 text encoder (Qwen3-VL-8B) from %s", path)
    return Ideogram46TextEncoder(qwen, tokenizer)


__all__ = [
    "CONTEXT_DIM",
    "TAP_LAYERS",
    "Ideogram46TextEncoder",
    "attach_taps",
    "load_ideogram46_text_encoder",
    "prompt_template",
]
