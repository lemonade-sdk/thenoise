"""Ideogram 4.6 DiT: the geometry off the header, the two token layouts, the
interleaved MRoPE, and the sequence layout the positions encode — plus the adapter's own
kernels, where the latent frame, the two guidance branches and CFG live.

The catalog-wide contracts (detection matrix, schedule shape, defaults, capabilities,
size alignment) arrive with the adapter and live in ``test_detect.py`` /
``test_schedules.py`` / ``test_catalog.py``.
"""
from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import pytest
import torch

from conftest import header_of, tiny_qwen_config, write_safetensors
from thenoise.dit.ideogram46.encoder import (
    CONTEXT_DIM,
    TAP_LAYERS,
    Ideogram46TextEncoder,
    attach_taps,
    prompt_template,
)
from thenoise.dit.ideogram46.latent import (
    LATENT_SCALE,
    LATENT_SHIFT,
    from_dit,
    to_dit,
)
from thenoise.dit.ideogram46.models import (
    ASSISTANT_PROMPT_TOKENS,
    IMAGE_POSITION_OFFSET,
    PATCH_SIZE,
    Ideogram46,
    Ideogram46Params,
    img_tokens,
    interleaved_mrope,
    pad_to_patch_size,
    tokens_to_img,
)
from thenoise.dit.ideogram46.sampling import (
    ALPHA,
    KNOWN_SIDE,
    LOGSNR_MAX,
    LOGSNR_MIN,
    MU,
    STD,
    get_schedule,
)
from thenoise.dit.ideogram46.utils import IDEOGRAM46_SIGNATURE, detect_params, load_ideogram46_dit
from thenoise.memory import MemoryManager
from thenoise.models.base import Conditioning
from thenoise.models.config import EncodePromptArgs, SamplingParams
from thenoise.models.ideogram46 import (
    MAX_REF_TOKENS,
    MAX_TEXT_TOKENS,
    Ideogram46Model,
)
from thenoise.utils.qwen_configs import QWEN3_VL_8B_INSTRUCT_CONFIG
from thenoise.utils.text_encoder import IM_END, IM_START
from thenoise.utils.positions import grid_positions
from thenoise.utils.rope import apply_rope_split_half
from thenoise.utils.safetensors import read_header
from thenoise.vae.flux2 import AutoencoderKLFlux2

# head_dim 8 is the smallest worth building: the split-half rotation needs an even
# head, and 4 slots are enough to see which axis each one took.
TINY = dict(
    num_heads=2,
    head_dim=8,
    num_layers=2,
    mlp_dim=32,
    in_channels=8,
    adaln_dim=8,
    context_in_dim=24,
    ref_in_channels=32,
)
Z = TINY["in_channels"]
AE = Z // (PATCH_SIZE * PATCH_SIZE)
REF_Z = Z * PATCH_SIZE ** 2

#: The adapter's own kernels move real latents, and the latent affine is stated against
#: the released channel count — so they run the released 128 channels through a trunk of
#: TINY's width, which costs nothing the channels are not in.
ADAPTER = dict(TINY, in_channels=AutoencoderKLFlux2.z_dim,
               ref_in_channels=AutoencoderKLFlux2.z_dim * PATCH_SIZE ** 2)
ADAPTER_Z = ADAPTER["in_channels"]


def _tiny_adapter_dit() -> Ideogram46:
    torch.manual_seed(0)
    return Ideogram46(Ideogram46Params(**ADAPTER)).to(torch.float32).eval().requires_grad_(False)


def _tiny_dit(dtype: torch.dtype = torch.float32) -> Ideogram46:
    torch.manual_seed(0)
    return Ideogram46(Ideogram46Params(**TINY)).to(dtype).eval().requires_grad_(False)


def _table(dit: Ideogram46, seq, name: str = "joint"):
    """The rotary table a run stores for one branch, from that branch's own positions."""
    dit.pe_embedder.clear()
    return dit.pe_embedder.store(name, seq.positions)


def _checkpoint_state(dit: Ideogram46) -> dict:
    """The tiny DiT's state in the released file's own spelling.

    The one difference is the attention's QK norms, which the checkpoint calls
    ``norm_q``/``norm_k``; the runtime-only attention config the ComfyUI exports carry is
    added too, since the load has to drop it.
    """
    state = {key: value.detach().clone() for key, value in dit.state_dict().items()}
    state = {
        key.replace("qk_norm.query_norm", "norm_q").replace("qk_norm.key_norm", "norm_k"): value
        for key, value in state.items()
    }
    state["layers.0.attention.comfy_attention.config"] = torch.tensor(
        list(b"{}"), dtype=torch.uint8
    )
    return state


# ------------------------------------------------------------------ the checkpoint


def test_a_checkpoint_header_is_enough_to_read_the_geometry(tmp_path):
    path = write_safetensors(tmp_path / "tiny.safetensors", _checkpoint_state(_tiny_dit()))

    params = detect_params(path)

    assert params == Ideogram46Params(**TINY)


def test_the_checkpoint_loads_back_exactly(tmp_path):
    dit = _tiny_dit()
    path = write_safetensors(tmp_path / "tiny.safetensors", _checkpoint_state(dit))

    loaded = load_ideogram46_dit(path, detect_params(path), device="cpu", dtype=torch.float32)

    reference = dit.state_dict()
    for key, value in loaded.state_dict().items():
        assert key in reference, key
        assert torch.allclose(value.float(), reference[key].float(), atol=1e-7), key


def test_a_file_without_the_reference_projection_is_refused(tmp_path):
    """An Ideogram 4 file is this backbone without `ref_latent_proj`: half-loading it
    would build a reference path with no weights behind it.
    """
    state = {
        key: value
        for key, value in _checkpoint_state(_tiny_dit()).items()
        if not key.startswith(("ref_latent_proj.", "reference_latent_indicator."))
    }
    path = write_safetensors(tmp_path / "ideogram4.safetensors", state)

    with pytest.raises(ValueError, match="Ideogram 4.6"):
        detect_params(path)


def test_the_signature_names_only_modules_the_file_carries(tmp_path):
    path = write_safetensors(tmp_path / "tiny.safetensors", _checkpoint_state(_tiny_dit()))

    header = read_header(path)

    assert header.identifies(IDEOGRAM46_SIGNATURE)
    assert not header_of(["input_proj.weight", "llm_cond_norm.weight",
                          "adaln_proj.weight", "layers.0.attention.qkv.weight",
                          "final_layer.linear.weight"]).identifies(IDEOGRAM46_SIGNATURE)


# ---------------------------------------------------------------- target tokens


def _coded_latent(height: int, width: int) -> torch.Tensor:
    """A latent whose every cell says which channel, row and column it came from."""
    return torch.tensor(
        [
            [
                [ch * 100 + row * 10 + col for col in range(width)]
                for row in range(height)
            ]
            for ch in range(Z)
        ],
        dtype=torch.float32,
    )


def test_a_target_token_is_one_cell_with_its_patch_places_first():
    height, width = 3, 4
    latents = _coded_latent(height, width)

    tokens = img_tokens(latents[None])

    assert tokens.shape == (1, height * width, Z)
    # The stored channel is (c, patch row, patch column) with the AE channel slowest;
    # the token puts the patch places first.
    for ch in range(Z):
        c, pi, pj = ch // 4, (ch // 2) % 2, ch % 2
        stored = latents[c * 4 + pi * 2 + pj]
        for row in range(height):
            for col in range(width):
                token = row * width + col
                assert tokens[0, token, pi * 2 * AE + pj * AE + c] == stored[row, col]


def test_the_target_layout_round_trips():
    latents = _coded_latent(3, 5)[None]

    assert torch.equal(tokens_to_img(img_tokens(latents), 3, 5), latents)


# -------------------------------------------------------------- reference tokens


def test_a_reference_token_is_a_two_by_two_block_of_cells():
    height, width = 4, 6
    latents = _coded_latent(height, width)[None]

    tokens, grid_h, grid_w = _tiny_dit().ref_tokens(latents)

    assert (grid_h, grid_w) == (height // 2, width // 2)
    assert tokens.shape == (1, grid_h * grid_w, REF_Z)
    # Cell (row, col) of the token grid is the 2x2 block of latent cells there, its 512
    # dims ordered (row cell, patch row, column cell, patch column, channel).
    for row in range(grid_h):
        for col in range(grid_w):
            dims = torch.stack(
                [
                    latents[0, c * 4 + pi * 2 + pj, 2 * row + hi, 2 * col + wj]
                    for hi in range(2)
                    for pi in range(2)
                    for wj in range(2)
                    for pj in range(2)
                    for c in range(AE)
                ]
            )
            assert torch.equal(tokens[0, row * grid_w + col], dims)


def test_an_odd_latent_side_wraps_up_to_a_whole_cell():
    latents = _coded_latent(3, 3)[None]

    tokens, grid_h, grid_w = _tiny_dit().ref_tokens(latents)
    padded = pad_to_patch_size(latents, (PATCH_SIZE, PATCH_SIZE))

    assert (grid_h, grid_w) == (2, 2)
    assert padded.shape[-2:] == (4, 4)
    # Circular, so the cell that had no partner is the far edge's own, not zeros.
    assert torch.equal(padded[0, :, 3, :3], latents[0, :, 0, :3])
    assert torch.equal(padded[0, :, :3, 3], latents[0, :, :3, 0])
    assert torch.isfinite(tokens).all()


# ------------------------------------------------------------------------- rope


def test_each_rope_slot_takes_the_axis_the_section_assigns_it():
    head_dim = 128
    section = (24, 20, 20)
    positions = torch.tensor([[3.0, 5.0, 7.0]])

    cos, sin = interleaved_mrope(head_dim, 5000000.0, section)(positions)

    inv = 1.0 / (5000000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    expected = torch.where(
        torch.arange(head_dim // 2) < 3 * torch.tensor(section)[torch.arange(head_dim // 2) % 3],
        torch.tensor([3.0, 5.0, 7.0])[torch.arange(head_dim // 2) % 3],
        torch.tensor(3.0),
    ) * inv
    assert cos.shape == sin.shape == (1, 1, 1, head_dim // 2)
    assert torch.allclose(cos[0, 0, 0], expected.cos(), atol=1e-6)
    assert torch.allclose(sin[0, 0, 0], expected.sin(), atol=1e-6)


def test_a_rope_slot_turns_the_pair_it_names():
    head_dim = 8
    positions = torch.tensor([[1.0, 2.0, 3.0]])
    cos, sin = interleaved_mrope(head_dim, 10000.0, (24, 20, 20))(positions)
    query = torch.arange(head_dim, dtype=torch.float32)[None, None, None]

    out = apply_rope_split_half(query, cos, sin)[0, 0, 0]

    inv = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angle = torch.tensor([1.0, 2.0, 3.0, 1.0]) * inv  # t, h, w, then t again
    first, second = query[0, 0, 0, : head_dim // 2], query[0, 0, 0, head_dim // 2:]
    assert torch.allclose(out[: head_dim // 2], first * angle.cos() - second * angle.sin(), atol=1e-6)
    assert torch.allclose(out[head_dim // 2:], second * angle.cos() + first * angle.sin(), atol=1e-6)


def test_a_grid_lays_its_cells_row_major_over_all_three_axes():
    ids = grid_positions([1, 2, 3], start=[7, 7, 7])

    assert ids.shape == (6, 3)
    assert torch.equal(ids[:, 1], torch.tensor([7.0, 7.0, 7.0, 8.0, 8.0, 8.0]))
    assert torch.equal(ids[:, 2], torch.tensor([7.0, 8.0, 9.0, 7.0, 8.0, 9.0]))
    assert torch.equal(ids[:, 0], torch.full((6,), 7.0))


# ------------------------------------------------------------------- the sequence


def test_the_prompt_keeps_its_trailing_assistant_tokens_only_without_references():
    dit = _tiny_dit()
    context = torch.zeros(1, 11, TINY["context_in_dim"])
    ref = torch.zeros(1, Z, 4, 4)

    text_only = dit.build_sequence(context, (2, 2))
    with_ref = dit.build_sequence(context, (2, 2), [ref])

    assert text_only.prefix_length == 11
    assert with_ref.prefix_length == 11 - ASSISTANT_PROMPT_TOKENS + 4


def test_the_target_grid_sits_at_its_offset_and_the_reference_continues_the_text():
    dit = _tiny_dit()
    context = torch.zeros(1, 9, TINY["context_in_dim"])
    ref = torch.zeros(1, Z, 4, 4)

    without = dit.build_sequence(context, (2, 3))
    with_ref = dit.build_sequence(context, (2, 3), [ref])

    target = grid_positions([1, 2, 3], start=[IMAGE_POSITION_OFFSET] * 3)
    # The target is where it always is, whatever precedes it.
    assert torch.equal(without.positions[-6:], target)
    assert torch.equal(with_ref.positions[-6:], target)
    # The text runs 0..L-1 on all three axes, and a reference grid starts where the
    # shortened text ended.
    assert torch.equal(
        without.positions[:6],
        torch.arange(6, dtype=torch.float32).unsqueeze(1).expand(6, 3),
    )
    ref_start = 9 - ASSISTANT_PROMPT_TOKENS
    assert torch.equal(
        with_ref.positions[ref_start : ref_start + 4],
        grid_positions([1, 2, 2], start=[ref_start] * 3),
    )


def test_the_rope_table_covers_every_token_of_the_sequence():
    dit = _tiny_dit()
    context = torch.zeros(1, 6, TINY["context_in_dim"])
    ref = torch.zeros(1, Z, 6, 4)

    seq = dit.build_sequence(context, (3, 3), [ref])
    cos, sin = _table(dit, seq)

    assert cos.shape == sin.shape == (
        1, 1, seq.prefix_length + 9, TINY["head_dim"] // 2
    )
    assert dit.pe_embedder["joint"][0] is cos
    assert seq.grid == (3, 3)


# ------------------------------------------------------------------- the forward


def test_a_forward_answers_the_velocity_in_the_packed_layout():
    dit = _tiny_dit()
    latents = torch.randn(1, Z, 4, 6)
    context = torch.randn(1, 7, TINY["context_in_dim"])

    seq = dit.build_sequence(context, (4, 6))
    out = dit(latents, torch.tensor([0.7]), seq, _table(dit, seq))

    assert out.shape == latents.shape
    assert torch.isfinite(out).all()


def test_a_forward_answers_the_velocity_for_an_edit_too():
    dit = _tiny_dit()
    latents = torch.randn(1, Z, 4, 6)
    context = torch.randn(1, 9, TINY["context_in_dim"])
    refs = [torch.randn(1, Z, 4, 4), torch.randn(1, Z, 3, 5)]

    seq = dit.build_sequence(context, (4, 6), refs)
    out = dit(latents, torch.tensor([0.7]), seq, _table(dit, seq))

    assert out.shape == latents.shape
    assert torch.isfinite(out).all()


def test_the_answer_comes_back_negated():
    """The head's output is the negative of the velocity the flow ODE integrates, which
    is the sign the engine's ``x -= delta * v`` integration wants.
    """
    dit = _tiny_dit()
    latents = torch.randn(1, Z, 4, 6)
    seq = dit.build_sequence(torch.randn(1, 7, TINY["context_in_dim"]), (4, 6))
    head_out = {}
    dit.final_layer.register_forward_hook(
        lambda _module, _input, output: head_out.__setitem__("out", output)
    )

    out = dit(latents, torch.tensor([0.4]), seq, _table(dit, seq))

    assert torch.allclose(out, -tokens_to_img(head_out["out"], 4, 6))


def test_the_timestep_reaches_the_embedder_as_its_complement():
    """The scalar embedder reads the x0 weight, which is the axis upstream integrates
    in — from 0 with pure noise. The DiT is handed the flow timestep, so the embedder
    sees the complement of what it is called with.
    """
    dit = _tiny_dit()
    latents = torch.randn(1, Z, 2, 2)
    seq = dit.build_sequence(torch.randn(1, 5, TINY["context_in_dim"]), (2, 2))
    seen = {}
    dit.t_embedding.register_forward_pre_hook(
        lambda _module, args: seen.__setitem__("t", args[0])
    )

    dit(latents, torch.tensor([0.25]), seq, _table(dit, seq))

    assert torch.allclose(seen["t"], torch.tensor([0.75]))


# --------------------------------------------------------------- the denoising ladder


def _release_ladder(steps: int, mu: float) -> list[tuple[float, float]]:
    """The release's own loop, answered in the flow timestep.

    Upstream schedules the x0 weight — ``1 - sigmoid(mu + std * ndtri(u))`` over a
    uniform ``u``, clamped — and walks it backwards, calling the model at the far end of
    each interval and stepping the difference.
    """
    u = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64)
    weight = 1.0 - torch.sigmoid(mu + STD * torch.special.ndtri(u))
    weight = weight.clamp(
        1.0 / (1.0 + math.exp(0.5 * LOGSNR_MAX)),
        1.0 / (1.0 + math.exp(0.5 * LOGSNR_MIN)),
    )
    return [
        (1.0 - float(weight[i + 1]), float(weight[i]) - float(weight[i + 1]))
        for i in range(steps - 1, -1, -1)
    ]


@pytest.mark.parametrize("canvas", [(512, 512), (1024, 1024), (1920, 1088)])
@pytest.mark.parametrize("steps", [12, 20])
def test_the_ladder_walks_the_release_preset(steps, canvas):
    width, height = canvas
    mu = MU + ALPHA * math.log((width * height) / (KNOWN_SIDE * KNOWN_SIDE))
    laddered = get_schedule(steps, width, height)
    released = _release_ladder(steps, mu)

    assert len(laddered) == steps + 1
    for k, (t, delta) in enumerate(released):
        assert float(laddered[k]) == pytest.approx(t, abs=1e-12)
        # The terminal rung is the one this engine moves, so the step that ended on it is
        # the one step that differs.
        if k < steps - 1:
            assert float(laddered[k] - laddered[k + 1]) == pytest.approx(delta, abs=1e-12)


def test_the_ladder_keeps_the_clamped_start_and_ends_clean():
    """The first rung is the noisiest level the checkpoint has training density inside —
    the released clamp, kept exactly as both the maker's scheduler and ComfyUI's
    ``Ideogram4Scheduler`` compute it, since the state a run starts from is unit-variance
    noise wherever the ladder's first rung sits. The last rung is not kept: the release
    stops 5.5e-4 above clean and hands that to its decoder, while ComfyUI overwrites it
    with 0 to finish the denoise, which is what this engine's own contract wants too.
    """
    ladder = get_schedule(12, 1024, 1024)

    assert ladder[0] == pytest.approx(1.0 / (1.0 + math.exp(-LOGSNR_MAX / 2)))
    assert ladder[-1] == 0.0
    assert all(a > b for a, b in zip(ladder, ladder[1:]))


def test_mu_is_stated_at_the_canvas_the_ladder_is_scaled_against():
    steps = 20
    middle = steps // 2
    home = get_schedule(steps, KNOWN_SIDE, KNOWN_SIDE)
    larger = get_schedule(steps, KNOWN_SIDE * 2, KNOWN_SIDE * 2)

    # ndtri(1/2) is 0, so the middle rung is the resolution-shifted mu itself.
    assert home[middle] == pytest.approx(1.0 / (1.0 + math.exp(-MU)))
    assert larger[middle] > home[middle]


# ------------------------------------------------------------------ the latent frame


def test_the_affine_is_stated_against_the_normalized_latent():
    """Both frames are the Flux.2 VAE's latent through a set of BN statistics, so the map
    between them is a nudge: the release's own pair, which is stated against the VAE's
    raw latent, sits near 1.6 and would show up here at a glance.
    """
    assert len(LATENT_SCALE) == len(LATENT_SHIFT) == AutoencoderKLFlux2.z_dim
    assert len(LATENT_SCALE) == Ideogram46Params().in_channels
    assert 0.9 < min(LATENT_SCALE) < max(LATENT_SCALE) < 1.2
    assert -0.5 < min(LATENT_SHIFT) < max(LATENT_SHIFT) < 0.5


def test_the_latent_affine_round_trips():
    canonical = torch.randn(2, len(LATENT_SCALE), 3, 5)

    assert torch.allclose(from_dit(to_dit(canonical)), canonical, atol=1e-6)


def test_the_affine_is_one_affine_per_channel():
    channels = len(LATENT_SCALE)
    zeros = torch.zeros(1, channels, 4, 3)

    shift = to_dit(zeros)
    scale = to_dit(torch.ones_like(zeros)) - shift

    assert torch.equal(shift, shift[0, :, 0, 0].view(1, -1, 1, 1).expand_as(shift))
    assert torch.equal(scale, scale[0, :, 0, 0].view(1, -1, 1, 1).expand_as(scale))
    # Both tables land on the channel axis, in its own order.
    assert torch.allclose(shift[0, :, 0, 0], torch.tensor(LATENT_SHIFT), atol=1e-6)
    assert torch.allclose(scale[0, :, 0, 0], torch.tensor(LATENT_SCALE), atol=1e-6)


# --------------------------------------------------------------------- the conditioner

TINY_TAPS = (0, 2, 4)  # conftest's five-layer Qwen3-VL, read like the released one


@pytest.fixture(scope="module")
def tiny_qwen():
    """A Qwen3-VL shrunk to what a CPU forward costs nothing, with the real tokenizer."""
    from transformers import Qwen3VLForConditionalGeneration

    from thenoise.utils.text_encoder import (
        QWEN25_TOKENIZER_CONFIG_DIR,
        QWEN3_VL_TOKENIZER_OVERRIDES,
        load_qwen3_vl_tokenizer,
    )

    qwen = Qwen3VLForConditionalGeneration(tiny_qwen_config()).eval().requires_grad_(False)
    tokenizer, _ = load_qwen3_vl_tokenizer(
        QWEN25_TOKENIZER_CONFIG_DIR,
        max_length=64,
        overrides=QWEN3_VL_TOKENIZER_OVERRIDES,
    )
    return qwen, tokenizer


@pytest.fixture(scope="module")
def tiny_encoder(tiny_qwen):
    qwen, tokenizer = tiny_qwen
    return Ideogram46TextEncoder(qwen, tokenizer, taps=TINY_TAPS).eval()


def test_the_conditioning_is_the_taps_end_to_end(tiny_encoder):
    with torch.no_grad():
        out = tiny_encoder.encode("a red fox")

    assert out.shape[0] == 1
    assert out.shape[2] == len(TINY_TAPS) * tiny_qwen_config().text_config.hidden_size
    assert torch.isfinite(out).all()


def test_the_taps_are_interleaved_with_the_lowest_layer_first(tiny_qwen):
    """The layout ``llm_cond_proj``'s weights are laid out against: for each hidden
    dimension the 13 taps adjacent, ascending — ``[tap0[0], tap1[0], tap2[0], tap0[1], …]``.

    Both reference implementations build it by permuting to ``[B, L, H, taps]`` and
    reshaping, so it is *not* ``cat``. A block-major concatenation holds the same numbers
    in another order: the run still samples a picture, and the prompt arrives at the DiT
    as noise.
    """
    qwen, tokenizer = tiny_qwen
    hidden = tiny_qwen_config().text_config.hidden_size
    whole = Ideogram46TextEncoder(qwen, tokenizer, taps=TINY_TAPS).eval()
    singles = [Ideogram46TextEncoder(qwen, tokenizer, taps=(layer,)).eval()
               for layer in TINY_TAPS]

    with torch.no_grad():
        interleaved = whole.encode("a red fox")
        each = [one.encode("a red fox") for one in singles]

    assert interleaved.shape == (*each[0].shape[:2], len(TINY_TAPS) * hidden)
    for index, tap in enumerate(each):
        assert torch.allclose(interleaved[..., index::len(each)], tap)


def test_the_last_tap_is_taken_before_the_final_norm(tiny_qwen):
    """The thirteenth tap is the last layer's output as the final norm sees it, which is
    why the taps are hooks rather than ``output_hidden_states``.
    """
    qwen, tokenizer = tiny_qwen
    encoder = Ideogram46TextEncoder(qwen, tokenizer, taps=TINY_TAPS).eval()
    norm = qwen.model.language_model.norm
    seen = {}
    norm.register_forward_pre_hook(lambda _m, args: seen.__setitem__("in", args[0]))
    norm.register_forward_hook(lambda _m, _i, out: seen.__setitem__("out", out))

    with torch.no_grad():
        taps = encoder.encode("a red fox")

    # The last tap is the last of each hidden dimension's group, not the last block.
    last = taps[..., len(TINY_TAPS) - 1::len(TINY_TAPS)]
    assert torch.equal(last, seen["in"])
    assert not torch.equal(last, seen["out"])


def test_a_collector_refuses_a_pass_that_never_ran(tiny_qwen):
    """A layer that never ran would otherwise answer a shorter conditioning, and the DiT
    would read the missing taps as whatever the previous step left there.
    """
    qwen, _ = tiny_qwen
    collect = attach_taps(qwen.model.language_model, TINY_TAPS)
    input_ids = torch.zeros(1, 3, dtype=torch.long)

    with torch.no_grad():
        qwen.model(input_ids=input_ids, mm_token_type_ids=torch.zeros_like(input_ids))
        assert len(collect()) == len(TINY_TAPS)
        with pytest.raises(RuntimeError, match="no hidden state captured"):
            collect()


def test_the_taps_are_every_third_layer_up_to_the_last_one():
    """The released tap set against the released layer count: every third layer, then the
    model's last one — which is what makes the thirteenth tap the pre-norm one.
    """
    layers = QWEN3_VL_8B_INSTRUCT_CONFIG["text_config"]["num_hidden_layers"]

    assert TAP_LAYERS == (*range(0, layers - 2, 3), layers - 1)
    assert len(TAP_LAYERS) == 13


def test_the_encoder_and_the_dit_agree_on_the_conditioning_width():
    assert CONTEXT_DIM == Ideogram46Params().context_in_dim


def test_the_prompt_is_a_single_user_turn():
    wrapped = prompt_template("a cat")

    assert wrapped.startswith(IM_START + "user\n")
    assert wrapped.endswith(IM_START + "assistant\n")
    assert wrapped.count(IM_START) == 2
    assert wrapped.count(IM_END) == 1


def test_the_tokens_the_dit_drops_are_the_generation_marker(tiny_qwen):
    """An edit's sequence loses the marker's tokens, so the marker had better be what the
    DiT's slice costs — and dropping it is only equal to never having sent it.
    """
    _, tokenizer = tiny_qwen

    marker = tokenizer(IM_START + "assistant\n", add_special_tokens=False)["input_ids"]
    with_marker = tokenizer(prompt_template("a cat"), add_special_tokens=False)["input_ids"]
    user_turn = tokenizer(IM_START + "user\na cat" + IM_END + "\n", add_special_tokens=False)["input_ids"]

    assert len(marker) == ASSISTANT_PROMPT_TOKENS
    assert with_marker[:-ASSISTANT_PROMPT_TOKENS] == user_turn


# ------------------------------------------------------------------- the adapter


def _adapter(dit: Optional[Ideogram46] = None) -> Ideogram46Model:
    """The adapter without ``__init__``: a tiny DiT, a stub VAE, nothing else.

    The kernels the pipeline calls on a run — the frame crossing, the per-branch
    sequences, the forward, the two budgets — read no weights and no device, so they are
    all testable against this.
    """
    model = object.__new__(Ideogram46Model)
    model.device = "cpu"
    model.dtype = torch.float32
    model.memory = MemoryManager("cpu", "cpu")
    model.dit = _tiny_adapter_dit() if dit is None else dit
    model.vae = SimpleNamespace(z_dim=ADAPTER_Z, spatial_compression=16)
    return model


def _ask(**kwargs) -> SamplingParams:
    args = dict(height=64, width=96, steps=12, seed=0, guidance_scale=1.0,
                sampler="euler")
    args.update(kwargs)
    return SamplingParams(**args)


def test_the_adapter_hands_the_dit_its_own_frame_and_gives_the_canonical_one_back():
    """``prepare_latent`` and ``finalize_latent`` are one crossing of the affine and back,
    so a run that starts and ends canonical never sees the frame in between."""
    model = _adapter()
    canonical = torch.randn(1, ADAPTER_Z, 4, 6)

    inside = model.prepare_latent(canonical, Conditioning(cond=torch.randn(1, 5, TINY["context_in_dim"])), _ask())

    assert torch.equal(inside, to_dit(canonical))
    assert torch.allclose(model.finalize_latent(inside, _ask()), canonical, atol=1e-6)


def test_each_guidance_branch_gets_its_own_sequence_and_rope_table():
    """The unconditional prompt is another length, so its positions are another set: one
    table for both would rotate one branch's tokens through the other's positions."""
    model = _adapter()
    cond = Conditioning(cond=torch.randn(1, 5, TINY["context_in_dim"]),
                        null=torch.randn(1, 9, TINY["context_in_dim"]))

    model.prepare_latent(torch.randn(1, ADAPTER_Z, 4, 6), cond, _ask())

    assert model._seq.prefix.shape[1] == 5
    assert model._un_seq.prefix.shape[1] == 9
    assert model._un_seq.positions.shape[0] == model._seq.positions.shape[0] + 4
    tables = model.dit.pe_embedder
    for seq, name in ((model._seq, "joint"), (model._un_seq, "joint_uncond")):
        cos, sin = tables[name]
        assert cos.shape[-2] == sin.shape[-2] == seq.positions.shape[0]


def test_denoise_step_runs_one_pass_without_guidance_and_two_with():
    """One forward per step at the preset, the unconditional pass only when it is asked
    for, and the answer in the layout the solver handed in."""
    model = _adapter()
    cond = Conditioning(cond=torch.randn(1, 5, TINY["context_in_dim"]),
                        null=torch.randn(1, 7, TINY["context_in_dim"]))
    latents = model.prepare_latent(torch.randn(1, ADAPTER_Z, 4, 6), cond, _ask())
    seen = []
    model.dit.register_forward_pre_hook(lambda _m, _a: seen.append(1))

    plain = model.denoise_step(latents, torch.tensor(0.6), cond, 1.0, 0)
    assert len(seen) == 1 and plain.shape == latents.shape

    guided = model.denoise_step(latents, torch.tensor(0.6), cond, 2.0, 0)
    assert len(seen) == 3

    pe = model.dit.pe_embedder
    pos = model.dit(latents, torch.tensor([0.6]), model._seq, pe["joint"])
    neg = model.dit(latents, torch.tensor([0.6]), model._un_seq, pe["joint_uncond"])
    assert torch.allclose(plain, pos)
    assert torch.allclose(guided, neg + 2.0 * (pos - neg))


def test_a_canvas_the_release_trained_on_needs_no_words_and_one_it_did_not_gets_them(caplog):
    model = _adapter()
    caplog.set_level(logging.WARNING, logger="thenoise.models.ideogram46")

    assert model.resolve_size(1000, 500) == (1008, 512)   # rounded up, nothing said
    assert caplog.text == ""

    assert model.resolve_size(128, 128) == (128, 128)     # still runs, still answered
    assert "256" in caplog.text
    caplog.clear()
    assert model.resolve_size(4096, 512) == (4096, 512)
    assert "aspect" in caplog.text


def test_an_unnamed_edit_is_sampled_at_its_reference_fitted_size():
    """Not enlarged, not cropped, and floored onto a whole reference token: one token
    covers 32x32 pixels, so a side has to land there."""
    model = _adapter()

    assert model.default_edit_size(2000, 1000) == (1984, 992)
    assert model.default_edit_size(512, 512) == (512, 512)


def test_a_long_prompt_is_counted_and_kept_whole(caplog):
    """The budget is a training bound, not a window: nothing is truncated, because a cut
    prompt is a worse surprise than an off-distribution one."""
    model = _adapter()
    length = MAX_TEXT_TOKENS + 7
    model.text_encoder = lambda prompt: torch.randn(1, length, TINY["context_in_dim"])
    caplog.set_level(logging.WARNING, logger="thenoise.models.ideogram46")

    cond = model.encode_prompt(EncodePromptArgs(prompt="a cat"))

    assert cond.cond.shape[1] == length
    assert cond.null is None
    assert f"{length} tokens" in caplog.text


def test_references_past_the_token_budget_are_said_once(caplog):
    """144x144 reference tokens is one over the released budget, and every one of them is
    attended — the warning is about time and distribution, not about a dropped picture."""
    model = _adapter()
    tokens = 144 * 144
    assert tokens > MAX_REF_TOKENS >= (143 * 143)
    ref = torch.zeros(1, ADAPTER_Z, 2 * 144, 2 * 144)
    caplog.set_level(logging.WARNING, logger="thenoise.models.ideogram46")

    model._warn_reference_budget([ref])

    assert f"{tokens} reference tokens" in caplog.text
