"""The H3-Image DiT: its packed layout, its head bank, and the geometry read off a file.

Built at a reduced width here, because the contract is structure.
"""
from __future__ import annotations

import json
from itertools import groupby

import pytest
import torch
from safetensors.torch import save_file

from conftest import TINY_HIDDEN, tiny_qwen_config, write_safetensors
from thenoise.dit.h3.encoder import (
    _truncate_qwen3_vl,
    layer_count,
    vision_token_tags,
)
from thenoise.dit.h3 import sampling as h3_sampling
from thenoise.dit.h3.checkpoint import H3_IMAGE_SIGNATURE, detect_params, load_h3_image_dit
from thenoise.dit.h3.image import H3ImageDiT
from thenoise.dit.h3.layout import COND_TIMESTEP, Layout, frame_grid, pad_to_patch
from thenoise.dit.h3.trunk import H3Params, _spans
from thenoise.dit.kvcache import KVCache
from thenoise.samplers import sigma_ladder

TINY_SIGMAS = (1.0, 0.5, 0.0)

def _tiny_params(**over) -> H3Params:
    base = dict(
        hidden_size=48,
        num_layers=1,
        token_refiner_layers=1,
        num_heads=2,
        head_dim=16,
        ffn_hidden_size=32,
        latents_dim=4,
        text_dim=16,
        rope_inv_freq=2,
        adaln_grid=5,
        adaln_dim=3,
        pdd_steps=2,
        pdd_sigmas=TINY_SIGMAS,
    )
    return H3Params(**{**base, **over})


def _tiny_dit(params: H3Params | None = None) -> H3ImageDiT:
    """A built instance with its two empty buffers filled in: unfilled they hold whatever
    the allocator left, usually NaN.
    """
    torch.manual_seed(0)
    dit = H3ImageDiT(params or _tiny_params()).eval().requires_grad_(False)
    dit.adaln_t_table.normal_()
    dit.rope.inv_freq.copy_(torch.tensor([1.0, 0.25]))
    return dit


def _forward(dit, latent, sigma, context, layout, **kwargs) -> torch.Tensor:
    """A forward with this branch's rotary table stored, as ``prepare_latent`` does."""
    dit.prepare_rope(layout, context.dtype)
    return dit(latent, sigma, context, layout, **kwargs)


# ------------------------------------------------------------------ geometry


def test_patchify_round_trips_through_the_head():
    dit = _tiny_dit()
    latent = torch.randn(1, 4, 6, 8)
    rows = dit.patchify(latent)
    assert rows.shape == (3 * 4, 4 * 4)  # (h/2 * w/2) rows of C*2*2
    assert torch.allclose(dit.unpatchify(rows, (6, 8)), latent)


def test_patch_rows_are_area_normalised():
    """A tall and a wide lattice of one area span the same coordinate stretch."""
    tall, _ = frame_grid(2, 8)
    wide, _ = frame_grid(8, 2)
    assert torch.allclose(tall[:, 0], wide[:, 1])
    assert torch.allclose(tall[:, 1], wide[:, 0])


def test_pad_to_patch_repeats_the_edge_and_reports_the_original():
    padded, (h, w) = pad_to_patch(torch.ones(1, 2, 3, 4), (1, 2, 2))
    assert (h, w) == (3, 4)
    assert padded.shape == (1, 2, 4, 4)
    assert torch.equal(padded[..., 2, :], padded[..., 3, :])


# --------------------------------------------------------------------- layout


def test_layout_segments_cover_the_sequence_in_order():
    layout = Layout.image(text_len=4, latent_h=4, latent_w=6, refs=[(2, 4), (4, 4)])
    kinds = [kind for _, _, kind in layout.segments]
    assert kinds == ["text", "video", "ref_img", "ref_img"]

    assert layout.segments[0][0] == 0
    for (_, end, _), (start, _, _) in zip(layout.segments, layout.segments[1:]):
        assert end == start
    assert layout.segments[-1][1] == layout.seq_len
    assert layout.video_span == layout.segments[1][:2]

    # (2,4) is one row of patches x two; (4,4) is 2x2; the target (4,6) is 2x3.
    assert [end - start for start, end, _ in layout.segments] == [4, 6, 2, 4]
    assert layout.video_rows == 12


def test_layout_puts_references_one_time_unit_apart():
    """Reference rows sit on the target's grid one time unit earlier."""
    layout = Layout.image(text_len=3, latent_h=2, latent_w=2, refs=[(2, 2), (2, 2)])
    rows = {kind: layout.position_ids[start:stop]
            for start, stop, kind in layout.segments}
    ref_rows = [layout.position_ids[start:stop]
                for start, stop, kind in layout.segments if kind == "ref_img"]
    assert rows["text"][:, 0].tolist() == [0.0, 1.0, 2.0]
    assert torch.equal(rows["text"][:, 1:], torch.zeros(3, 2))
    assert [float(r[:, 0][0]) for r in ref_rows] == [3.0, 4.0]
    assert rows["video"][:, 0].unique().tolist() == [5.0]


def test_layout_without_references_is_text_then_target():
    layout = Layout.image(text_len=2, latent_h=4, latent_w=4)
    assert [kind for _, _, kind in layout.segments] == ["text", "video"]
    assert layout.audio_span is None


def test_modulation_rows_follow_the_step_and_the_tags():
    layout = Layout.image(text_len=4, latent_h=2, latent_w=2)
    timesteps = layout.timesteps(0.5)
    assert layout.modulation_rows(timesteps) == [(0, 4, 1), (4, 5, 0)]  # text tag 1, visual 0

    tags = torch.tensor([1, 0, 0, 1])
    assert layout.modulation_rows(timesteps, tags) == [
        (0, 1, 1), (1, 3, 0), (3, 4, 1), (4, 5, 0)]


def test_a_reference_is_modulated_at_its_own_timestep():
    """The step's ``t`` modulates the prompt and the target; a reference is read at
    ``COND_TIMESTEP``, which is its own row of the table: reading it at the step's own
    conditions it as picture-to-be-cleaned.
    """
    layout = Layout.image(text_len=3, latent_h=2, latent_w=2, refs=[(2, 2)])
    timesteps = layout.timesteps(0.5)
    assert timesteps.values == (0.5, COND_TIMESTEP)
    assert timesteps.rows == {"text": 0, "video": 0, "ref_img": 1}
    assert layout.modulation_rows(timesteps) == [(0, 3, 1), (3, 4, 0), (4, 5, 3)]
    # At the last step the two coincide, and the table collapses to the one row.
    timesteps = layout.timesteps(COND_TIMESTEP)
    assert timesteps.values == (COND_TIMESTEP,)
    assert set(timesteps.rows.values()) == {0}


# ---------------------------------------------------------------- head bank


def test_pdd_head_bank_uses_one_head_per_interval_of_its_own_schedule():
    dit = _tiny_dit()
    final = dit.final_layer
    weight = final.video_out.weight.reshape(2, -1, final.video_out.weight.shape[1])
    bias = final.video_out.bias.reshape(2, -1)

    head_first = final._bank(final.video_out, 1.0, torch.tensor(TINY_SIGMAS))
    assert torch.equal(head_first[0], weight[0])
    assert torch.equal(head_first[1], bias[0])

    head_second = final._bank(final.video_out, 0.5, torch.tensor(TINY_SIGMAS))
    assert torch.allclose(head_second[0], weight[0] + weight[1])
    assert torch.allclose(head_second[1], bias[0] + bias[1])


def test_pdd_head_bank_averages_the_intervals_a_wider_step_spans():
    """One step over the whole grid takes the dt-weighted mean of both heads: row 0 is a
    complete head and every later row a delta, so the weights are distances.
    """
    dit = _tiny_dit()
    final = dit.final_layer
    weight = final.video_out.weight.reshape(2, -1, final.video_out.weight.shape[1])
    folded = final._bank(final.video_out, 1.0, torch.tensor([1.0, 0.0]))
    assert torch.allclose(folded[0], weight[0] + 0.5 * weight[1])


def test_head_bank_demands_the_schedule_it_is_stepping_through():
    dit = _tiny_dit()
    with pytest.raises(ValueError, match="needs the sigma schedule"):
        dit.final_layer._bank(dit.final_layer.video_out, 1.0, None)


def test_a_ladder_bent_off_its_grid_still_takes_one_head_per_interval():
    """A head answers an interval of the grid, not a sigma: a run that walks a ladder of
    the bank's own length takes head i at step i, where matching its sigmas back to the
    distilled grid would hand every step the interval behind it.
    """
    dit = _tiny_dit()
    final = dit.final_layer
    rows = final.video_out.weight.reshape(2, -1, final.video_out.weight.shape[1])
    bent = torch.tensor((1.0, 0.75, 0.0))

    assert torch.equal(final._bank(final.video_out, 1.0, bent)[0], rows[0])
    assert torch.allclose(final._bank(final.video_out, 0.75, bent)[0], rows[0] + rows[1])


def test_a_step_told_another_timestep_still_answers_with_its_own_head(monkeypatch):
    """The trunk reads the timestep it is handed; the head bank keeps the sigma the solver
    stands at, because a head answers the interval it was distilled for.
    """
    dit = _tiny_dit()
    seen = {}
    real = dit.final_layer.forward

    def spy(x, t_emb, video, sigma, sample_sigmas, audio=None):
        seen["sigma"], seen["t_emb"] = sigma, t_emb
        return real(x, t_emb, video, sigma, sample_sigmas, audio)

    monkeypatch.setattr(dit.final_layer, "forward", spy)
    latent = torch.randn(1, 4, 4, 4)
    _forward(dit, latent, 0.5, torch.randn(1, 3, 48), Layout.image(3, 4, 4),
             sample_sigmas=torch.tensor(TINY_SIGMAS), trunk_sigma=0.9)

    assert seen["sigma"] == 0.5
    assert torch.allclose(seen["t_emb"], dit.time_embedding([0.1], latent.device))


def test_forward_needs_no_schedule_for_a_single_head():
    params = _tiny_params(pdd_steps=1, pdd_sigmas=(1.0, 0.0))
    dit = _tiny_dit(params)
    out = _forward(dit, torch.randn(1, 4, 4, 4), 1.0, torch.randn(1, 3, params.hidden_size),
                   Layout.image(3, 4, 4))
    assert out.shape == (1, 4, 4, 4)


# ------------------------------------------------------------------ forward


def test_forward_returns_the_targets_velocity():
    dit = _tiny_dit()
    params = dit.params
    latent = torch.randn(1, params.latents_dim, 6, 6)
    context = torch.randn(1, 5, params.hidden_size)
    out = _forward(dit, latent, 0.75, context, Layout.image(5, 6, 6),
                   sample_sigmas=torch.tensor(TINY_SIGMAS))

    assert out.shape == latent.shape
    assert torch.isfinite(out).all()
    assert out.dtype == latent.dtype


def test_forward_cuts_the_padding_back_off_an_odd_latent():
    dit = _tiny_dit()
    params = dit.params
    latent = torch.randn(1, params.latents_dim, 5, 7)
    layout = Layout.image(2, 6, 8)  # the padded shape
    out = _forward(dit, latent, 1.0, torch.randn(1, 2, params.hidden_size), layout,
                   sample_sigmas=torch.tensor(TINY_SIGMAS))
    assert out.shape == (1, params.latents_dim, 5, 7)


def test_forward_rejects_a_layout_built_for_another_shape():
    dit = _tiny_dit()
    with pytest.raises(ValueError, match="layout was built for"):
        dit(torch.randn(1, 4, 6, 6), 1.0, torch.randn(1, 2, 48), Layout.image(2, 4, 4),
            sample_sigmas=torch.tensor(TINY_SIGMAS))


def test_forward_demands_the_rope_table_of_its_branch():
    dit = _tiny_dit()
    with pytest.raises(KeyError, match="no entry for"):
        dit(torch.randn(1, 4, 4, 4), 1.0, torch.randn(1, 3, 48), Layout.image(3, 4, 4),
            sample_sigmas=torch.tensor(TINY_SIGMAS))


def test_references_join_the_sequence_without_reaching_the_output():
    dit = _tiny_dit()
    params = dit.params
    latent = torch.randn(1, params.latents_dim, 4, 4)
    context = torch.randn(1, 3, params.hidden_size)
    ref = torch.randn(1, params.latents_dim, 2, 2)

    plain = _forward(dit, latent, 1.0, context, Layout.image(3, 4, 4),
                     sample_sigmas=torch.tensor(TINY_SIGMAS))
    with_ref = _forward(dit, latent, 1.0, context, Layout.image(3, 4, 4, [(2, 2)]), refs=[ref],
                        sample_sigmas=torch.tensor(TINY_SIGMAS))
    assert with_ref.shape == plain.shape
    assert not torch.allclose(with_ref, plain)


def test_kv_cache_freezes_the_references_and_reproduces_the_full_sequence():
    """Fill (references present) then read (references dropped, K/V cached) == the packed
    forward. Exact at one latent and one sigma; across steps the cache is an
    approximation by design.
    """
    dit = _tiny_dit()
    params = dit.params
    latent = torch.randn(1, params.latents_dim, 4, 4)
    context = torch.randn(1, 3, params.hidden_size)
    ref = torch.randn(1, params.latents_dim, 2, 2)
    layout = Layout.image(3, 4, 4, [(2, 2)])
    dit.prepare_rope(layout, torch.float32)
    sigmas = torch.tensor(TINY_SIGMAS)

    full = dit(latent, 0.5, context, layout, refs=[ref], sample_sigmas=sigmas)
    kv = KVCache("run")
    filled = dit(latent, 0.5, context, layout, refs=[ref], sample_sigmas=sigmas, kv=kv)
    assert kv.filled
    read = dit(latent, 0.5, context, layout, sample_sigmas=sigmas, kv=kv)

    assert torch.allclose(filled, full, atol=1e-6)
    assert torch.allclose(read, full, atol=1e-6)
    # One pair of buffers, sized to the whole packed sequence.
    bufs = next(iter(kv._buffers.values()))
    assert bufs.capacity == layout.seq_len


def test_kv_cache_holds_every_reference_of_the_run():
    """Several references are one suffix: the cached span is their combined length."""
    dit = _tiny_dit()
    params = dit.params
    latent = torch.randn(1, params.latents_dim, 4, 4)
    context = torch.randn(1, 3, params.hidden_size)
    refs = [torch.randn(1, params.latents_dim, 2, 2), torch.randn(1, params.latents_dim, 2, 4)]
    layout = Layout.image(3, 4, 4, [(2, 2), (2, 4)])
    dit.prepare_rope(layout, torch.float32)
    sigmas = torch.tensor(TINY_SIGMAS)

    full = dit(latent, 0.5, context, layout, refs=refs, sample_sigmas=sigmas)
    kv = KVCache("run")
    dit(latent, 0.5, context, layout, refs=refs, sample_sigmas=sigmas, kv=kv)
    read = dit(latent, 0.5, context, layout, sample_sigmas=sigmas, kv=kv)
    assert torch.allclose(read, full, atol=1e-6)
    assert next(iter(kv._buffers.values())).capacity == layout.seq_len


def test_reference_rows_are_mixed_with_the_noise_their_timestep_promises():
    """The noise stream restarts per reference, so a second one does not inherit the first
    one's draws.
    """
    dit = _tiny_dit()
    ref = torch.ones(1, 4, 2, 2)
    target = torch.zeros(1, 4, 2, 2)
    rows = dit._codec_rows(target, [ref, ref], seed=7)
    first, second = rows[1:2], rows[2:]

    # 16 values for the one patch row a (2,2) latent makes, from a stream that restarts
    # per reference.
    noise = torch.randn(1, 16, generator=torch.Generator("cpu").manual_seed(7))
    assert torch.allclose(first, COND_TIMESTEP * ref.reshape(1, -1) + (1 - COND_TIMESTEP) * noise)

    # The target's own rows are fed as they are, and they are packed first.
    assert torch.equal(rows[0:1], target.reshape(1, -1))

    assert torch.equal(first, second)
    assert not torch.equal(first, dit._codec_rows(target, [ref], seed=8)[1:2])


def test_attention_normalizes_each_heads_query_and_key():
    """A declared-but-unapplied norm loads cleanly and predicts plausible noise, so the
    assertion is that moving the weights moves the output.
    """
    dit = _tiny_dit()
    attn = dit.blocks[0].attn
    x = torch.randn(1, 6, dit.params.hidden_size)
    base = attn(x)

    for name in ("query_norm", "key_norm"):
        norm = getattr(attn.qk_norm, name)
        with torch.no_grad():
            norm.weight.mul_(1.5)
        perturbed = attn(x)
        with torch.no_grad():
            norm.weight.div_(1.5)
        assert not torch.allclose(perturbed, base), f"{name} is not on the path"
        assert torch.allclose(attn(x), base)


def test_refine_text_projects_the_prompt_to_the_trunk():
    dit = _tiny_dit()
    assert dit.refine_text(torch.randn(1, 6, 16)).shape == (1, 6, 48)


def test_rope_rotates_part_of_the_head_and_passes_the_rest():
    dit = _tiny_dit()
    cos, sin = dit.pe_embedder.store("t", torch.rand(4, 3, dtype=torch.float64),
                                     dtype=torch.float32)
    assert cos.shape == (1, 1, 4, dit.params.rope_dim // 2)
    assert dit.params.rope_dim < dit.params.head_dim  # a partial rotation
    assert torch.allclose(cos.pow(2) + sin.pow(2), torch.ones_like(cos), atol=1e-5)


def test_time_embedding_interpolates_the_curve_and_clamps():
    dit = _tiny_dit()
    dit.adaln_t_table.copy_(torch.arange(15, dtype=torch.float32).reshape(5, 3))
    grid = dit.params.adaln_grid
    at_half = dit.time_embedding([0.5], torch.device("cpu"))
    row = (grid - 1) * 0.5
    assert torch.allclose(at_half[0], torch.lerp(
        torch.arange(15, dtype=torch.float32).reshape(5, 3)[int(row)],
        torch.arange(15, dtype=torch.float32).reshape(5, 3)[int(row) + 1],
        torch.tensor(row - int(row)),
    ))
    beyond = dit.time_embedding([1.0, 4.0], torch.device("cpu"))
    assert torch.equal(beyond[0], beyond[1])  # both clamp to the curve's top row


# ----------------------------------------------------------- geometry from a file


def _write_dit(tmp_path, dit, params, sigmas=TINY_SIGMAS) -> str:
    """A file in the release's own key spelling: it names the QK norms ``q_norm``/``k_norm``."""
    path = tmp_path / "h3-dit.safetensors"
    save_file(
        {k.replace("qk_norm.query_norm", "q_norm").replace("qk_norm.key_norm", "k_norm"):
         v.contiguous() for k, v in dit.state_dict().items()},
        str(path),
        metadata={"config": json.dumps(
            {"transformer": {"pdd_steps": params.pdd_steps, "pdd_sigmas": list(sigmas)}}
        )},
    )
    return str(path)


def test_detect_params_reads_the_head_bank_and_its_grid(tmp_path):
    dit = _tiny_dit()
    detected = detect_params(_write_dit(tmp_path, dit, dit.params), H3_IMAGE_SIGNATURE)
    assert detected == dit.params


def test_loader_restores_every_weight(tmp_path):
    dit = _tiny_dit()
    path = _write_dit(tmp_path, dit, dit.params)
    loaded = load_h3_image_dit(path, detect_params(path, H3_IMAGE_SIGNATURE), device="cpu", dtype=torch.float32)

    loaded_state = loaded.state_dict()
    assert loaded_state.keys() == dit.state_dict().keys()
    for key, tensor in dit.state_dict().items():
        assert torch.equal(loaded_state[key], tensor), key


def test_load_keeps_the_fp32_islands_at_fp32(tmp_path):
    """A BF16 run moves the trunk and leaves the modulation curve and the head bank FP32."""
    dit = _tiny_dit()
    path = _write_dit(tmp_path, dit, dit.params)
    loaded = load_h3_image_dit(path, detect_params(path, H3_IMAGE_SIGNATURE), device="cpu", dtype=torch.bfloat16)

    assert loaded.final_layer.video_out.weight.dtype == torch.float32
    assert loaded.video_patch_proj.weight.dtype == torch.float32
    assert loaded.adaln_t_table.dtype == torch.float32
    assert loaded.blocks[0].adaln_proj.linear.weight.dtype == torch.float32
    assert loaded.blocks[0].norm1.weight.dtype == torch.bfloat16
    assert loaded.blocks[0].attn.qkv_proj.weight.dtype == torch.bfloat16


def test_a_bf16_run_keeps_the_stream_at_bf16(tmp_path):
    """The FP32 islands must not widen the trunk they feed: a promoted stream runs every
    later norm and GEMM at the wrong width.
    """
    dit = _tiny_dit()
    path = _write_dit(tmp_path, dit, dit.params)
    loaded = load_h3_image_dit(path, detect_params(path, H3_IMAGE_SIGNATURE), device="cpu", dtype=torch.bfloat16)

    block = loaded.blocks[0]
    modulation = block.adaln_proj(loaded.time_embedding((0.5, COND_TIMESTEP), torch.device("cpu")))
    assert modulation[0].dtype == torch.bfloat16

    spans = _spans([(0, 6, 1), (6, 8, 3)], modulation)
    cos = torch.ones(1, 1, 8, loaded.params.rope_dim // 2, dtype=torch.bfloat16)
    out = block(torch.randn(1, 8, loaded.params.hidden_size, dtype=torch.bfloat16),
                spans, (cos, torch.zeros_like(cos)), None)
    assert out.dtype == torch.bfloat16


def test_a_bf16_edit_run_with_a_cache_stays_at_bf16(tmp_path):
    """Both errors this pins are silent in an FP32 test: a widened stream, and a K/V buffer
    narrower than the query.
    """
    dit = _tiny_dit()
    path = _write_dit(tmp_path, dit, dit.params)
    loaded = load_h3_image_dit(path, detect_params(path, H3_IMAGE_SIGNATURE), device="cpu", dtype=torch.bfloat16)
    p = loaded.params
    layout = Layout.image(3, 4, 4, [(2, 2)])
    loaded.prepare_rope(layout, torch.bfloat16)
    latent = torch.randn(1, p.latents_dim, 4, 4, dtype=torch.bfloat16)
    context = torch.randn(1, 3, p.hidden_size, dtype=torch.bfloat16)
    ref = torch.randn(1, p.latents_dim, 2, 2, dtype=torch.bfloat16)

    kv = KVCache("run")
    filled = loaded(latent, 0.5, context, layout, refs=[ref],
                    sample_sigmas=torch.tensor(TINY_SIGMAS), kv=kv)
    read = loaded(latent, 0.5, context, layout,
                  sample_sigmas=torch.tensor(TINY_SIGMAS), kv=kv)
    assert filled.dtype == read.dtype == torch.bfloat16
    assert torch.isfinite(filled).all() and torch.isfinite(read).all()


def test_detect_refuses_a_head_bank_that_disagrees_with_its_grid(tmp_path):
    dit = _tiny_dit()
    dit.video_patch_proj = torch.nn.Linear(8, 48)  # an 8-wide patch -> a 4-row bank
    path = _write_dit(tmp_path, dit, dit.params, sigmas=(1.0, 0.0))  # ... with 2 points
    with pytest.raises(ValueError, match="head bank is 4 rows"):
        detect_params(path, H3_IMAGE_SIGNATURE)


def test_detect_defaults_to_one_head_without_the_metadata(tmp_path):
    dit = _tiny_dit(_tiny_params(pdd_steps=1, pdd_sigmas=(1.0, 0.0)))
    path = tmp_path / "plain.safetensors"
    write_safetensors(path, {k.replace("qk_norm.query_norm", "q_norm")
                             .replace("qk_norm.key_norm", "k_norm"): v.contiguous()
                             for k, v in dit.state_dict().items()})
    assert detect_params(str(path), H3_IMAGE_SIGNATURE).pdd_steps == 1


# ------------------------------------------------------------------ schedule


def test_the_schedule_is_the_grid_itself_at_the_distilled_step_count():
    ladder = sigma_ladder(TINY_SIGMAS, 2)
    assert ladder == pytest.approx([1.0, 0.5, 0.0])


def test_a_coarser_schedule_walks_the_grid_index_not_the_sigma_axis():
    ladder = sigma_ladder(TINY_SIGMAS, 1)
    assert ladder == pytest.approx([1.0, 0.0])

    grid = (1.0, 0.9, 0.5, 0.0)
    # Four steps over three intervals: the index lands between points 1 and 2 at step 2.
    ladder = sigma_ladder(grid, 4)
    assert ladder[0] == pytest.approx(1.0)
    assert ladder[2] == pytest.approx(0.7)
    assert ladder[-1] == 0.0
    assert all(a > b for a, b in zip(ladder, ladder[1:]))


def test_a_shift_bends_a_grid_between_its_own_ends():
    bent = h3_sampling.shifted_grid((1.0, 0.9, 0.5, 0.0), 2.0)

    assert bent[0] == pytest.approx(1.0)
    assert bent[-1] == 0.0
    assert bent[1:-1] == pytest.approx([0.9473684, 0.6666667])


def test_a_lie_ratio_walks_toward_the_neighbour_it_names():
    ladder = (1.0, 0.6, 0.2, 0.0)
    ratios = (0.0, 0.5, -0.5, 1.0)

    assert h3_sampling.lie_sigma(0, ratios, ladder) == pytest.approx(1.0)
    assert h3_sampling.lie_sigma(1, ratios, ladder) == pytest.approx(0.8)
    assert h3_sampling.lie_sigma(2, ratios, ladder) == pytest.approx(0.1)
    assert h3_sampling.lie_sigma(3, ratios, ladder) == pytest.approx(0.2)
    assert h3_sampling.lie_sigma(1, (0.0, 9.0), ladder) == pytest.approx(1.0)
    assert h3_sampling.lie_sigma(2, (0.0,), ladder) == pytest.approx(0.2)
    assert h3_sampling.lie_sigma(0, (-1.0,), ladder) == pytest.approx(0.6)


# --------------------------------------------------------------- presentation


def test_vision_token_tags_cover_the_markers_framing_the_pictures():
    """A picture's span is its patches *and* the two markers around them."""
    image_pad, frame = 151655, 151652
    ids = torch.tensor([[7, frame, image_pad, image_pad, image_pad, frame, 9, 9]])
    tags = vision_token_tags(ids[0])
    assert tags.tolist() == [1, 0, 0, 0, 0, 0, 1, 1]


def test_a_prompt_without_pictures_is_all_text():
    assert vision_token_tags(torch.tensor([1, 2, 3])).tolist() == [1, 1, 1]


# --------------------------------------------------------------------- the conditioner
#
# ``encode`` is the part of the release that is neither shape nor arithmetic: the token
# types the truncated model asks for, and the sequence the DiT modulates being the one
# that was embedded.

@pytest.fixture(scope="module")
def tiny_conditioner():
    from PIL import Image

    from thenoise.dit.h3.encoder import H3TextEncoder, h3_tokenizer
    from thenoise.utils.text_encoder import PICTURE_LABEL, load_qwen3_vl_processor

    model = _truncate_qwen3_vl(tiny_qwen_config(), 2).eval().requires_grad_(False)
    tokenizer = h3_tokenizer()
    encoder = H3TextEncoder(model, tokenizer, load_qwen3_vl_processor(tokenizer),
                    picture_label=PICTURE_LABEL)
    return encoder.eval(), Image.new("RGB", (64, 64), "white")


LABELS = {"picture": "<Picture {}>: ", "clip": "<Video {}>: ", "sound": "<Audio {}>: "}


def presentation(media):
    from thenoise.dit.h3.encoder import presentation as build
    return build(media, "a fox", LABELS)


def test_a_clip_is_one_block_per_pair_of_frames():
    """An odd last frame repeats into the last block rather than being shown alone."""
    from PIL import Image

    from thenoise.dit.h3.encoder import GuideMedia
    from thenoise.utils.text_encoder import VIDEO_PAD as VIDEO_PAD
    frames = tuple(Image.new("RGB", (8, 8), shade)
                   for shade in ("white", "black", "white"))
    clip = GuideMedia("clip", frames, (0, 12, 24), 24.0, 3)
    text, images, videos, meta = presentation([clip])
    assert len(videos) == 2
    assert [one["frames_indices"] for one in meta] == [[0, 12], [24, 24]]
    assert text == "<Video 1>: " + VIDEO_PAD * 2 + "a fox"
    assert images == []


def test_the_ordinal_counts_across_keyframes_and_references():
    """One counter per kind over the whole run, because that is how a prompt names them."""
    from PIL import Image

    from thenoise.dit.h3.encoder import GuideMedia
    text, images, videos, meta = presentation([
        GuideMedia("picture", (Image.new("RGB", (8, 8)),)),
        GuideMedia("picture", (Image.new("RGB", (8, 8)),)),
        GuideMedia("sound"),
    ])
    assert text.index("<Picture 1>: ") < text.index("<Picture 2>: ") < text.index("<Audio 1>: ")
    assert len(images) == 2 and videos == [] and meta == []


def test_the_conditioner_reads_a_clip_and_a_sound_as_one_prompt(tiny_conditioner):
    from PIL import Image

    from thenoise.dit.h3.encoder import GuideMedia
    encoder, picture = tiny_conditioner
    # The fixture spells conditions the image release does; a clip needs the other one's.
    encoder.labels.update({"clip": "<Video {}>: ", "sound": "<Audio {}>: "})
    frames = tuple(Image.new("RGB", (64, 64), shade)
                   for shade in ("white", "black", "white"))
    media = [GuideMedia("picture", (picture,)),
             GuideMedia("clip", frames, (0, 12, 24), 24.0, 3),
             GuideMedia("sound")]
    embeds, mask, tags = encoder.encode("a fox", media)
    assert torch.isfinite(embeds).all() and mask.shape == embeds.shape[:2]
    assert int((tags == 0).sum()) > 0, "the vision blocks carry the visual tag"
    # A sound is a label and no vision: the same run without it is shorter by that label.
    shorter, _, _ = encoder.encode("a fox", media[:2])
    assert shorter.shape[1] < embeds.shape[1]


def test_truncation_sets_the_depth_and_replaces_the_norm():
    """The released file is a 32B cut to 50 layers, and the final RMSNorm went with the cut."""
    config = tiny_qwen_config()
    model = _truncate_qwen3_vl(config, 3)

    assert len(model.model.language_model.layers) == 3
    assert config.text_config.num_hidden_layers == 3
    assert isinstance(model.model.language_model.norm, torch.nn.Identity)
    assert not hasattr(model, "lm_head")


def test_layer_count_reads_the_depth_off_a_file(tmp_path):
    path = write_safetensors(
        tmp_path / "te.safetensors",
        {f"model.layers.{i}.self_attn.q_proj.weight": torch.zeros(1) for i in range(5)},
    )
    assert layer_count(path) == 5

    with pytest.raises(ValueError, match="no Qwen3-VL decoder layers"):
        layer_count(write_safetensors(tmp_path / "empty.safetensors", {"a.b": torch.zeros(1)}))


def test_the_conditioner_embeds_the_prompt_it_assembled(tiny_conditioner):
    encoder, picture = tiny_conditioner
    embeds, mask, tags = encoder.encode("make it red", [picture])

    assert embeds.shape[:1] == (1,) and embeds.shape[2] == TINY_HIDDEN
    assert mask.shape == tags.shape == embeds.shape[:2]
    assert int(mask.sum()) == mask.numel()  # one sequence, nothing padded
    assert torch.isfinite(embeds).all()

    # The picture and its two markers are one visual run; how many tokens a picture is
    # worth is the processor's business.
    visual = (tags[0] == 0).tolist()
    assert [k for k, _ in groupby(visual)] == [False, True, False]
    assert sum(visual) > 0
    assert visual.count(False) > 2  # "Picture 1: " and the prompt on both sides
    assert int((tags == 1).sum()) > 0

    again, _, again_tags = encoder.encode("make it red", [picture])
    assert torch.equal(again, embeds) and torch.equal(again_tags, tags)


def test_the_releases_own_tokens_reach_the_model_whole(tiny_conditioner):
    """`<d>` and the caption markers are one id each, at the ids the tokenizer ships.

    Unregistered they are ordinary text, which reads the wrong embedding rows; a prompt
    is allowed to contain them because the training data does.
    """
    from thenoise.utils.text_encoder import H3_SPECIAL_TOKENS

    encoder, _ = tiny_conditioner
    ids = encoder.processor(text=["<d>hello</d> <|caption_start|> keep <|cutoff|>"],
                            images=None)["input_ids"][0]

    for name in ("<d>", "</d>", "<|caption_start|>", "<|cutoff|>"):
        assert ids.count(H3_SPECIAL_TOKENS[name]) == 1, name


def test_a_special_token_that_lands_elsewhere_is_refused():
    """The released ids are only free while the base table stops where it does."""
    from thenoise.utils.text_encoder import add_fixed_special_tokens, load_tokenizer

    tokenizer = load_tokenizer()
    add_fixed_special_tokens(tokenizer, {"<nope>": 151669})

    with pytest.raises(ValueError, match="elsewhere than the released ids"):
        add_fixed_special_tokens(tokenizer, {"<nope>": 151670})


def test_an_empty_prompt_is_one_token_not_none(tiny_conditioner):
    """Nothing to tokenize is a request the pipeline can make; an empty sequence is not."""
    encoder, _ = tiny_conditioner
    embeds, _, tags = encoder.encode("", [])
    assert embeds.shape[:2] == (1, 1)
    assert tags.shape == (1, 1)
