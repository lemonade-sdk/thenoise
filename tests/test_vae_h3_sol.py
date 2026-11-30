"""The Sol video codec: the index tables its windowed walk runs on, the frame count they
imply, the stream order that keeps a clip from being held twice, and the loader that tells
one codec's file from the other's.

The decoder is the stock block, so nothing here re-tests that: what is tested is the walk.
"""
from __future__ import annotations

import pytest
import torch
from torch._dynamo.utils import counters

from conftest import h3_bracketed, write_safetensors
from thenoise.utils.dynamo import mark_token_axis
from thenoise.vae.h3 import (
    CLIP_LENGTH, SOL_BLOCK, TOKEN_DROP, Attention, AutoencoderKLH3SolVideo,
    AutoencoderKLH3Video, TemporalPlan, TransformerBlock, WindowedViTDecoder,
    load_h3_sol_vae, load_h3_video_family_vae, load_h3_video_vae,
)

#: A codec small enough to walk on CPU and wide enough for the walk to have more than one
#: of anything in it: 3 latent frames per temporal window and 4 cells per window edge. The
#: encoder keeps the release's strides, because those are what a loader reads a file
#: against and what the decoder's un-patchify has to answer.
WINDOW, BLOCK = 4, 3
CLIP = BLOCK * 4 - 3
SHAPES = [(1, 24, 1, 3, 4), (1, 24, 7, 3, 4), (2, 24, 5, 2, 2)]


def _tiny_sol(**kwargs) -> AutoencoderKLH3SolVideo:
    torch.manual_seed(0)
    vae = AutoencoderKLH3SolVideo(ch=32, dim=64, num_layers=2, window=WINDOW, block=BLOCK,
                                  frames_to_trim=3, clip_length=CLIP, token_drop=0, **kwargs)
    with torch.no_grad():
        vae.decoder.register_tokens.zero_()
        for blk in vae.decoder.blocks:
            blk.scale1.fill_(0.5)
            blk.scale2.fill_(0.5)
    return vae


def _stock(layers: int = 2) -> AutoencoderKLH3Video:
    torch.manual_seed(0)
    return AutoencoderKLH3Video(ch=32, dim=64, num_layers=layers, clip_length=CLIP,
                                token_drop=0)


@pytest.fixture
def tiny_sol() -> AutoencoderKLH3SolVideo:
    return _tiny_sol()


def _tables(vae, frames=7, height=3, width=4) -> dict:
    return vae.decoder._geometry(frames, height, width)


def _owed(schedule, blocks: int) -> list:
    """The driver index at which each block gets its write-back."""
    seen = [0] * blocks
    for index, done in enumerate(schedule["blocks_done"]):
        for block in done:
            seen[block] = index
    return seen


def _regions(rows: torch.Tensor, slot_rows: int) -> list:
    """The ring slots a window's rows live in, which is how many blocks it reads."""
    return (rows // slot_rows).unique().tolist()


# --- the index tables ---------------------------------------------------------


def test_rows_are_block_major_and_every_row_appears_once(tiny_sol):
    """A block's cells in ``(t, y, x)`` order, then its global rows, and nothing else."""
    frames, height, width = 7, 3, 4
    geo = _tables(tiny_sol, frames, height, width)
    plane, blocks = height * width, len(geo["rows"])
    global_rows = tiny_sol.decoder.num_global

    assert geo["rows"][-1][1] == frames * plane + global_rows * blocks
    tok, glob = geo["tok"].reshape(-1), geo["glob"].reshape(-1)
    assert len(torch.cat([tok, glob])) == len(torch.cat([tok, glob]).unique())
    assert len(torch.cat([tok, glob])) == geo["rows"][-1][1]

    # Within a block the cells are in grid order, so a row chunk is a plain linear call.
    start, stop = geo["rows"][1]
    cells = [r for r in tok.tolist() if start <= r < stop - global_rows]
    assert cells == sorted(cells)


def test_a_window_attends_its_own_cells_and_the_globals_of_what_it_reads(tiny_sol):
    """The key set is the window plus the globals of every block its temporal span touches.

    Globals are how information crosses between windows, so a window that missed one would
    not be a narrower window — it would be a disconnected one. Slot indices cannot name a
    block — two blocks share a slot, one live at a time — so this is stated of the live pair
    at the window's own driver index.
    """
    geo = _tables(tiny_sol)
    global_rows, slot_rows = tiny_sol.decoder.num_global, geo["slot_rows"]
    gslot = [set(g.tolist()) for g in geo["gslot"]]

    for schedule in geo["schedules"]:
        for b, batch in enumerate(schedule["windows_at"]):
            live = set().union(*(gslot[j] for j in (b, b - 1) if j >= 0))
            for own, keys in batch:
                own_rows = set(own.reshape(-1).tolist())
                extra = set(keys.reshape(-1).tolist()) - own_rows
                assert extra <= live, "a window reads globals no live block owns"
                assert len(extra) == global_rows * len(_regions(own, slot_rows))
                assert keys.shape[-1] == own.shape[-1] + len(extra)


def test_a_block_is_written_once_every_window_that_read_it_has_run(tiny_sol):
    """The order the write-back follows: a block waits for the last window that read it, a
    window straddling two blocks makes that the later one — so a block's rows are written
    while a later block's attention is still owed, which is what the split block is for —
    and it is written before the next block reuses its slot."""
    geo = _tables(tiny_sol)
    blocks, ring, slot_rows = len(geo["rows"]), tiny_sol.decoder.ring, geo["slot_rows"]
    straddling = 0

    for schedule in geo["schedules"]:
        owed = _owed(schedule, blocks)
        assert all(b <= owed[b] < b + ring for b in range(blocks))
        assert sorted(b for done in schedule["blocks_done"] for b in done) == list(
            range(blocks))

        for b, batch in enumerate(schedule["windows_at"]):
            for own, _ in batch:
                if len(_regions(own, slot_rows)) == ring:
                    straddling += 1
                    # Two slots in use means both live blocks are read, and the earlier one
                    # is written here rather than at its own index.
                    assert owed[b - 1] == b
    # The unshifted grid never straddles — its windows are the blocks — but the shifted one
    # exists precisely to walk across a boundary.
    assert straddling, "no temporal window straddled two blocks to walk through"


def test_the_ring_holds_two_blocks(tiny_sol):
    """Every row an attention call reads is inside two blocks' worth of slots, which is
    what lets q, k and v be a fixed size whatever the clip is."""
    geo = _tables(tiny_sol)
    live = tiny_sol.decoder.ring * geo["slot_rows"]
    for schedule in geo["schedules"]:
        for batch in schedule["windows_at"]:
            for own, keys in batch:
                assert int(keys.max()) < live
                # A temporal window straddles at most the two blocks the ring holds.
                assert (own // geo["slot_rows"]).unique().numel() <= tiny_sol.decoder.ring
    assert int(geo["gslot"].max()) < live


def test_the_unshifted_grid_is_the_blocks_themselves(tiny_sol):
    """One temporal window per block, so a block's own windows are all it takes to finish
    it — and it is the shifted grid beside this one that carries information across."""
    geo = _tables(tiny_sol)
    slot_rows = geo["slot_rows"]

    for b, batch in enumerate(geo["schedules"][0]["windows_at"]):
        for own, _ in batch:
            assert _regions(own, slot_rows) == [b % tiny_sol.decoder.ring]


def test_the_two_grids_partition_the_clip_and_differ_by_half_a_window(tiny_sol):
    """Each grid covers every cell exactly once, and the two are the same cover shifted —
    so no cell is only ever seen at a window edge."""
    frames, height, width = 7, 3, 4
    plain, shifted = _tables(tiny_sol, frames, height, width)["schedules"]

    for schedule in (plain, shifted):
        covered = 0
        for batch in schedule["windows_at"]:
            for own, _ in batch:
                assert own.shape[0] <= tiny_sol.decoder.max_windows
                covered += own.shape[0] * own.shape[1]
        assert covered == frames * height * width

    tok = _tables(tiny_sol, frames, height, width)["tok"]
    assert not torch.equal(plain["ids"][tok], shifted["ids"][tok])
    assert set(plain["ids"][tok].reshape(-1).tolist()) == set(
        shifted["ids"][tok].reshape(-1).tolist())


def test_global_rows_are_never_rotated(tiny_sol):
    """They stand for the block rather than for a place in it, so the rope reads them as
    background, while a window's own ids span the field the rope was trained on."""
    geo = _tables(tiny_sol)
    for schedule in geo["schedules"]:
        assert schedule["ids"][geo["glob"]].abs().max().item() == 0.0
        assert -1.0 <= schedule["ids"][geo["tok"]].min()
        assert schedule["ids"][geo["tok"]].max() <= 1.0


def test_the_schedules_alternate_by_layer(tiny_sol):
    """Two grids, and a layer takes one by parity, so every block sees both."""
    geo = _tables(tiny_sol)
    assert len(geo["schedules"]) == 2
    assert geo["schedules"][0]["ids"] is not geo["schedules"][1]["ids"]


def test_a_grid_wider_than_the_clip_is_one_window_per_temporal_span(tiny_sol):
    """Spans clip to the axis rather than emitting an empty or clipped-edge window."""
    decoder = WindowedViTDecoder(patch_size=2, dim=64, num_layers=1, patch_size_t=4,
                                 window=16, block=BLOCK)
    geo = decoder._geometry(4, 2, 2)
    spans = [b for b in geo["schedules"][0]["windows_at"] if b]
    assert all(len(batch) == 1 for batch in spans)
    assert sum(own.shape[0] * own.shape[1]
               for batch in geo["schedules"][0]["windows_at"] for own, _ in batch) == 4 * 2 * 2


def test_the_geometry_is_a_pure_function_of_the_shape(tiny_sol):
    """Two clips of one shape agree row for row, so nothing in a decode depends on order."""
    first, second = _tables(tiny_sol), _tables(tiny_sol)
    assert first["rows"] == second["rows"]
    assert torch.equal(first["tok"], second["tok"])
    assert torch.equal(first["glob"], second["glob"])
    assert torch.equal(first["gslot"], second["gslot"])


# --- the frame count ----------------------------------------------------------


@pytest.mark.parametrize("frames", [1, 2, 3, 5, 6, 9, 13, 17])
def test_the_frame_count_is_the_plan_the_trunk_lays_its_time_by(tiny_sol, frames):
    """``ratio_t`` frames per latent less the head of every block — the closed form the
    shared temporal plan already states, which is why the codec inherits its shape."""
    wanted = 4 * frames - tiny_sol.decoder.frames_to_trim * -(-frames // BLOCK)
    assert wanted == TemporalPlan.of(frames, clip_length=tiny_sol.clip_length,
                                     token_drop=tiny_sol.token_drop).frames
    got = sum(part.shape[2] for _, part in tiny_sol.decoder.iter_decode(
        torch.randn(1, 24, frames, 3, 4)))
    assert got == wanted


def test_the_decoder_answers_the_shape_it_promised(tiny_sol):
    for latent in SHAPES:
        wanted = tiny_sol.decode_output_shape(latent)
        got = tiny_sol.decode_to_pixels(torch.randn(latent))
        assert got.shape == wanted, latent


def test_a_lone_latent_is_one_frame(tiny_sol):
    """It is decoded as a block of copies of itself and the frame it stands for is kept."""
    assert [f.shape[2] for f in tiny_sol.decode_to_pixel_frames(torch.randn(1, 24, 1, 3, 4))] == [1]


def test_the_clip_arrives_whether_streamed_or_not(tiny_sol):
    z = torch.randn(2, 24, 5, 2, 2)
    streamed = torch.cat(list(tiny_sol.decode_to_pixel_frames(z)), dim=2)
    torch.testing.assert_close(streamed, tiny_sol.decode_to_pixels(z))


def test_a_batch_decodes_as_the_same_clips_decode_alone(tiny_sol):
    """The same answer to rounding, not bit for bit: folding the window axis into the clip's
    changes which kernel the reductions run on.

    The window batches are built from the shape alone and the global rows are filled per
    clip, so nothing in the walk knows which clip a row belongs to. A batch that drifted
    from the same clips run one at a time would be a batch whose rows had leaked across.
    """
    with torch.no_grad():
        tiny_sol.decoder.register_tokens.normal_(0, 0.1)
    z = torch.randn(2, 24, 5, 2, 2)
    together = tiny_sol.decode_to_pixels(z)
    alone = torch.cat([tiny_sol.decode_to_pixels(z[i:i + 1]) for i in range(2)], dim=0)
    drift = (together - alone).abs().amax() / together.abs().amax()
    assert drift.item() < 1e-5, drift.item()


def test_tiling_the_sol_decoder_is_refused(tiny_sol):
    """Tiling would hand each tile its own window grid and its own globals, which is not
    the field the decoder was distilled on — so it fails rather than answering quietly."""
    with pytest.raises(ValueError, match="whole clip"):
        tiny_sol._tiled_decode(torch.randn(1, 24, 5, 3, 4))


def test_a_clip_policy_the_window_cannot_walk_is_refused():
    """The frame count a decode owes is read off the clip policy, so a file whose clip is
    not a whole number of the decoder's temporal windows cannot be walked at all."""
    with pytest.raises(ValueError, match="temporal window"):
        AutoencoderKLH3SolVideo(ch=32, dim=64, num_layers=1, window=WINDOW, block=BLOCK,
                                clip_length=17, token_drop=3)


# --- the loader ---------------------------------------------------------------


def test_a_sol_file_loads_by_its_own_keys(tmp_path, tiny_sol):
    """Depth off the tensors, and both latent brackets folded into the layers beside them.

    The metadata is not consulted for geometry: a released Sol file states 36 layers in it
    while its tensors say 24.
    """
    path = write_safetensors(tmp_path / "sol.safetensors", h3_bracketed(tiny_sol))
    loaded = load_h3_sol_vae(path, device="cpu")

    assert isinstance(loaded, AutoencoderKLH3SolVideo)
    assert len(loaded.decoder.blocks) == len(tiny_sol.decoder.blocks)
    # The file states its depth; the window is this module's, and the clip policy comes from
    # metadata a fixture does not carry, so both land on the release's values.
    assert loaded.decoder.block == SOL_BLOCK
    assert loaded.clip_length == CLIP_LENGTH and loaded.token_drop == TOKEN_DROP
    assert "post_quant_conv.weight" not in loaded.state_dict()
    assert "quant_conv.weight" not in loaded.state_dict()
    assert loaded.decode_output_shape((1, 24, 5, 2, 2))[2] == 4 * 5 - 3


def test_the_family_loader_takes_either_file(tmp_path, tiny_sol):
    sol = write_safetensors(tmp_path / "sol.safetensors", h3_bracketed(tiny_sol))
    stock = write_safetensors(tmp_path / "stock.safetensors", h3_bracketed(_stock()))

    assert isinstance(load_h3_video_family_vae(sol, device="cpu"), AutoencoderKLH3SolVideo)
    assert type(load_h3_video_family_vae(stock, device="cpu")) is AutoencoderKLH3Video


def test_the_family_loader_refuses_what_is_neither(tmp_path):
    path = write_safetensors(tmp_path / "other.safetensors",
                             {"encoder.conv_in.weight": torch.zeros(8, 3, 3, 3, 3)})
    with pytest.raises(ValueError, match="neither"):
        load_h3_video_family_vae(path, device="cpu")


def test_each_specific_loader_refuses_the_other_file(tmp_path, tiny_sol):
    """The two trees fail each other's signature by name rather than half-loading, so only
    the family loader is ever asked to choose."""
    sol = write_safetensors(tmp_path / "sol.safetensors", h3_bracketed(tiny_sol))
    stock = write_safetensors(tmp_path / "stock.safetensors", h3_bracketed(_stock()))

    with pytest.raises(ValueError, match="signature"):
        load_h3_video_vae(sol, device="cpu")
    with pytest.raises(ValueError, match="signature"):
        load_h3_sol_vae(stock, device="cpu")


def test_a_sol_block_is_the_stock_block(tiny_sol):
    """The port's premise: a Sol checkpoint names every per-block tensor exactly what the
    released codec does, so the walk is all that differs."""
    assert isinstance(tiny_sol.decoder.blocks[0], TransformerBlock)

    sol = {k.replace("decoder.blocks.", "decoder.transformer_blocks.")
           for k in tiny_sol.state_dict() if k.startswith("decoder.blocks.")}
    stock = {k for k in _stock().state_dict() if k.startswith("decoder.transformer_blocks.")}
    assert sol == stock


# --- the compiled regions -----------------------------------------------------


def test_the_compiled_regions_trace_once_whatever_the_row_count(monkeypatch, tiny_sol):
    """The walk hands both regions a different row count as it goes — a clip's tail block is
    short, and one resolution is not another — and one graph has to serve them all.

    The suite's ``TORCHDYNAMO_DISABLE`` is read where ``torch.compile`` is applied, so the
    module's own pair is inert here: they are applied again, to the same methods.
    """
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    block = tiny_sol.decoder.blocks[0]
    rotate = torch.compile(Attention.rotate, fullgraph=True)
    write_back = torch.compile(TransformerBlock.post_attention, fullgraph=True)
    counts = sorted({stop - start for start, stop in _tables(tiny_sol)["rows"]})
    assert len(counts) > 1, "a walk with one row count proves nothing about the marks"

    try:
        with torch.no_grad():
            torch._dynamo.reset()
            counters.clear()
            for count in counts:
                query, key, _ = block.attn.project(torch.randn(1, count, 64), block.norm1)
                rope = tiny_sol.decoder.pos_embed(torch.rand(count, 3))
                mark_token_axis(query, key, *rope, dim=2)
                rotate(block.attn, query, key, rope)
            assert counters["stats"]["unique_graphs"] == 1

            torch._dynamo.reset()
            counters.clear()
            for count in counts:
                attended, before = (torch.randn(1, count, 64) for _ in range(2))
                mark_token_axis(attended, before, dim=1)
                write_back(block, attended, before)
            assert counters["stats"]["unique_graphs"] == 1
    finally:
        torch._dynamo.reset()


def test_the_compiled_regions_decode_as_the_eager_ones(monkeypatch, tiny_sol):
    """Fusing the chain must not move the answer, and a mark on the wrong axis is a wrong
    shape rather than a loud failure.
    """
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    torch._dynamo.reset()
    z = torch.randn(2, 24, 5, 2, 2)
    try:
        with torch.no_grad():
            eager = tiny_sol.decode_to_pixels(z)
            monkeypatch.setattr(Attention, "rotate",
                                torch.compile(Attention.rotate, fullgraph=True))
            monkeypatch.setattr(TransformerBlock, "post_attention",
                                torch.compile(TransformerBlock.post_attention, fullgraph=True))
            fused = tiny_sol.decode_to_pixels(z)
    finally:
        torch._dynamo.reset()
    torch.testing.assert_close(fused, eager)
