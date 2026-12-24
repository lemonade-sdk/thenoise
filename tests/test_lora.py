"""LoRA loading, naming, fusing, folding, applying and undoing.

Pure, tiny, CPU-only — the code whose failure mode is "the LoRA silently does
nothing", invisible to the user.
"""
from __future__ import annotations

import os

import pytest
import torch
import torch.nn as nn

from conftest import StubModel, place_lora, write_safetensors
from thenoise.dit.quantized import QuantizedLinear
from thenoise.errors import ModelReloadNeeded
from thenoise.models.flux_klein import FluxKleinModel
from thenoise.utils.lora import (
    AdapterSum,
    Dense,
    Kron,
    LoraMode,
    LowRank,
    Replacement,
    _combine,
    _normalize_lora_suffix,
    _parse,
    _parse_lora,
    _place,
    _projection_scale,
    apply_lora_to_model,
    undo_lora_on_model,
)
from thenoise.utils.lora_names import GATE_UP, QKV, Alias, Name, lora_names, stacked
from thenoise.utils.model_dir import list_safetensors
from thenoise.utils.fp32_linear import Fp32Linear
from thenoise.utils.rms_norm import RMSNorm

#: MOSS-Image's single-letter parts, whose fused name ends in a part name.
QKV_LETTERS = stacked("qkv", ("q", "k", "v"))


def _pair(adapters, name, out_features):
    """The one factor pair a target receives from the adapters under ``name``."""
    return _combine(adapters[name], out_features)


def _delta(down, up, scale: float = 1.0) -> torch.Tensor:
    """The weight delta of a factor pair carrying ``alpha / rank * strength``."""
    return (up * scale) @ down


# ------------------------------------------------- LoRA specs and the lora dir


@pytest.mark.parametrize(
    "spec,expected",
    [
        ("style", ("style.safetensors", 1.0)),          # suffix auto-appended
        ("style:0.8", ("style.safetensors", 0.8)),
        ("sub/style:0.7", ("sub/style.safetensors", 0.7)),
        ("already.safetensors", ("already.safetensors", 1.0)),
    ],
)
def test_parse_lora_spec(spec, expected):
    model = object.__new__(StubModel)
    model.lora_dir = "/tmp/loras"
    assert model._parse_lora_spec(spec) == expected


def test_a_spec_named_like_a_component_says_what_is_wrong():
    # A role word in front of a LoRA is the request's grammar leaking into the spec. It used to
    # come out as `could not convert string to float: ' style'`, naming neither the spec nor the
    # format the caller should have used.
    model = object.__new__(StubModel)
    model.lora_dir = "/tmp/loras"
    with pytest.raises(ValueError) as bad:
        model._parse_lora_spec("dit_low: style")
    message = str(bad.value)
    assert "dit_low: style" in message and "file:weight" in message


@pytest.mark.parametrize(
    "filename,ok",
    [
        ("style.safetensors", True),
        ("sub/style.safetensors", True),
        ("../etc/passwd", False),          # escapes the base directory
        ("sub/../../etc/passwd", False),
    ],
)
def test_resolve_lora_path_is_confined_to_lora_dir(tmp_path, filename, ok):
    model = object.__new__(StubModel)
    model.lora_dir = str(tmp_path)

    if ok:
        path = model._resolve_lora_path(filename)
        assert path == os.path.join(str(tmp_path), filename)
    else:
        with pytest.raises(ValueError, match="escapes base directory"):
            model._resolve_lora_path(filename)


def test_resolve_lora_path_rejects_absolute_paths(tmp_path):
    """The guard is on the resolved path, so an absolute path can't sneak in."""
    model = object.__new__(StubModel)
    model.lora_dir = str(tmp_path)

    with pytest.raises(ValueError, match="escapes base directory"):
        model._resolve_lora_path("/etc/passwd")


def test_resolve_lora_path_requires_a_lora_dir():
    model = object.__new__(StubModel)
    model.lora_dir = ""
    with pytest.raises(ValueError, match="base directory is not set"):
        model._resolve_lora_path("style.safetensors")


def test_list_safetensors_short_names_sorted_recursive(tmp_path):
    for rel in [
        "12345_something.safetensors",
        "67890_other.safetensors",
        "sub/style.safetensors",
        "not_a_lora.txt",
    ]:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")

    assert list_safetensors(str(tmp_path)) == ["12345_something", "67890_other", "sub/style"]
    assert list_safetensors("") == []


def test_absent_lora_spec_has_a_stable_hash():
    model = object.__new__(StubModel)
    assert model._make_lora_spec_hash(None) == "__none__"


def test_lora_spec_hash_is_order_insensitive():
    model = object.__new__(StubModel)
    assert model._make_lora_spec_hash([]) == "__none__"
    assert model._make_lora_spec_hash(["a:0.5", "b:1.0"]) == model._make_lora_spec_hash(
        ["b:1.0", "a:0.5"]
    )
    assert model._make_lora_spec_hash(["a:0.5"]) != model._make_lora_spec_hash(["a:0.6"])


# ------------------------------------------------------------- suffix spellings


@pytest.mark.parametrize(
    "raw,canonical",
    [
        ("blocks.0.attn.lora_down.weight", "blocks.0.attn.lora_A.weight"),
        ("blocks.0.attn.lora_up.weight", "blocks.0.attn.lora_B.weight"),
        ("blocks.0.attn.lora.down.weight", "blocks.0.attn.lora_A.weight"),
        ("blocks.0.attn.lora.up.weight", "blocks.0.attn.lora_B.weight"),
        ("blocks.0.attn.lora_A", "blocks.0.attn.lora_A.weight"),
        ("blocks.0.attn.lora_B", "blocks.0.attn.lora_B.weight"),
        # PEFT puts the adapter name between the factor and the leaf, and it is
        # whatever the trainer called the adapter, not always "default".
        ("blocks.0.attn.to_q.lora_A.default.weight", "blocks.0.attn.to_q.lora_A.weight"),
        ("blocks.0.attn.to_q.lora_B.default.weight", "blocks.0.attn.to_q.lora_B.weight"),
        ("blocks.0.attn.to_q.lora_A.my_adapter.weight", "blocks.0.attn.to_q.lora_A.weight"),
        # Already canonical (diffusers) forms pass through untouched.
        ("blocks.0.attn.lora_A.weight", "blocks.0.attn.lora_A.weight"),
        ("blocks.0.attn.lora_B.weight", "blocks.0.attn.lora_B.weight"),
        # Alphas and unrelated leaves are left alone.
        ("blocks.0.attn.alpha", "blocks.0.attn.alpha"),
        ("blocks.0.attn.bias", "blocks.0.attn.bias"),
        ("blocks.0.attn.base_layer.weight", "blocks.0.attn.base_layer.weight"),
    ],
)
def test_normalize_lora_suffix(raw, canonical):
    out = _normalize_lora_suffix({raw: torch.ones(1)})
    assert list(out) == [canonical]


def test_normalize_lora_suffix_collapses_a_whole_peft_state_dict():
    """The two PEFT factors and their alpha end up matchable as one target."""
    out = _normalize_lora_suffix(
        {
            "blocks.0.attn.to_q.lora_A.default.weight": torch.ones(1),
            "blocks.0.attn.to_q.lora_B.default.weight": torch.ones(1),
            "blocks.0.attn.to_q.alpha": torch.ones(1),
        }
    )
    assert set(out) == {
        "blocks.0.attn.to_q.lora_A.weight",
        "blocks.0.attn.to_q.lora_B.weight",
        "blocks.0.attn.to_q.alpha",
    }
    adapters, left = _parse_lora(out)
    assert not left
    assert set(adapters) == {"blocks.0.attn.to_q"}


# ---------------------------------------------------------- naming conventions

_TARGET = "blocks.0.attn.k_proj"

# Convention -> the LoRA target name used by the training tool.
NAMING_CONVENTIONS = {
    "sd-scripts": f"lora_unet_{_TARGET.replace('.', '_')}",
    "underscored-bare": _TARGET.replace(".", "_"),
    "dotted-bare": _TARGET,
    "diffusion_model-prefixed": f"diffusion_model.{_TARGET}",
    "model.diffusion_model-prefixed": f"model.diffusion_model.{_TARGET}",
    "transformer-prefixed": f"transformer.{_TARGET}",
    "PEFT-wrapped": f"base_model.model.{_TARGET}",
    "doubly-prefixed": f"diffusion_model.transformer.{_TARGET}",
    "lycoris": f"lycoris_{_TARGET.replace('.', '_')}",
    "lora_transformer": f"lora_transformer_{_TARGET.replace('.', '_')}",
    "lora_unet-double-underscore": f"lora_unet__{_TARGET.replace('.', '_')}",
}


@pytest.mark.parametrize("name", NAMING_CONVENTIONS.values(), ids=NAMING_CONVENTIONS)
def test_lora_names_resolve_every_convention(name):
    assert lora_names([_TARGET])[name][1] == Name(_TARGET)


def test_a_lora_for_a_different_layer_is_not_borrowed():
    assert "blocks.0.attn.q_proj" not in lora_names([_TARGET])


def test_a_layer_also_goes_by_its_checkpoint_name_in_every_spelling():
    names = lora_names([_TARGET], native={_TARGET: "blocks.0.self_attn.k"})
    assert names["lora_unet_blocks_0_self_attn_k"][1] == Name(_TARGET)
    assert names["diffusion_model.blocks.0.self_attn.k"][1] == Name(_TARGET)


def test_two_layers_sharing_a_name_keep_the_first_and_say_so(caplog):
    names = lora_names(["a.b_c", "a_b.c"])
    assert names["a_b_c"][1] == Name("a.b_c")
    assert caplog.text.count("fits both a.b_c and a_b.c") == 1


def test_a_layer_keeps_its_own_name_when_another_layer_aliases_it():
    names = lora_names(["x.gate_up", "x.proj"], [GATE_UP])
    assert names["x.proj"][1] == Name("x.proj")
    assert names["x.gate_layer"][1] == Name("x.gate_up", 0, 2)


@pytest.mark.parametrize(
    "half",
    [{f"{_TARGET}.lora_A.weight": torch.ones(2, 4)}, {f"{_TARGET}.lokr_w1": torch.ones(2, 2)}],
    ids=["lora", "lokr"],
)
def test_half_a_factor_pair_is_not_a_lora(half):
    adapters, left = _parse(half, lora_names([_TARGET]))
    assert adapters == {}
    assert left == list(half)


# ------------------------------------------------------------ attention fusion


def _qkv_lora(
    rank: int = 2,
    in_f: int = 4,
    out_f: int = 6,
    prefix: str = "blocks.0.attn.",
    alphas: dict | None = None,
    present: tuple = ("q", "k", "v"),
) -> dict:
    """Separate to_q/to_k/to_v factors, optionally with per-projection alphas."""
    keys = {}
    for i, which in enumerate(("q", "k", "v")):
        if which not in present:
            continue
        keys[f"{prefix}to_{which}.lora_A.weight"] = torch.arange(
            rank * in_f, dtype=torch.float32
        ).reshape(rank, in_f) + i
        keys[f"{prefix}to_{which}.lora_B.weight"] = torch.arange(
            out_f * rank, dtype=torch.float32
        ).reshape(out_f, rank) + 10 * i
        alpha = None if alphas is None else alphas.get(which)
        if alpha is not None:
            keys[f"{prefix}to_{which}.alpha"] = torch.tensor(float(alpha))
    return keys


def test_fuse_qkv_builds_a_pair_whose_delta_is_the_stack_of_the_projections():
    """The fused rank-3r delta must equal the three separate merges stacked up.

    That equality is the whole reason the fusion is correct — it pins the row
    order, the block-diagonal layout of up (q must not leak into the k/v rows) and
    the zero fill, without spelling out the matrices: the three separate LoRAs,
    each applied with ``r/r == 1``, are reproduced by one application on the
    fused projection.
    """
    sd = _qkv_lora()
    fused = place_lora(sd, ["blocks.0.attn.qkv"], [QKV])

    assert set(fused) == {"blocks.0.attn.qkv"}
    pair = _pair(fused, "blocks.0.attn.qkv", 18)
    # down = cat(dim=0) -> (3r, in); up = block_diag(up_q, up_k, up_v) -> (out, 3r) with
    # out = out_q + out_k + out_v, i.e. the fused projection's output width.
    assert pair.down.shape == (6, 4)
    assert pair.up.shape == (18, 6)

    per_projection = [
        _delta(sd[f"blocks.0.attn.to_{w}.lora_A.weight"],
               sd[f"blocks.0.attn.to_{w}.lora_B.weight"])
        for w in "qkv"
    ]
    assert torch.allclose(pair.delta(), torch.cat(per_projection, dim=0), rtol=1e-6)


def test_fuse_qkv_folds_each_projection_alpha():
    """Per-projection ``alpha/rank`` must survive the fusion (ComfyUI semantics).

    ComfyUI applies each projection separately with its own ``alpha/rank``; a
    fused pair carries a single rank (``3r``), so the scales are folded into the
    factors. Without that, a LoRA with ``alpha != rank`` silently comes out at
    the wrong strength (the fused default ``3r/3r`` is always 1).
    """
    alphas = {"q": 8.0, "k": 2.0, "v": None}  # rank 2 -> scales 4.0, 1.0, 1.0
    sd = _qkv_lora(alphas=alphas)
    fused = place_lora(sd, ["blocks.0.attn.qkv"], [QKV])

    per_projection = [
        _delta(
            sd[f"blocks.0.attn.to_{w}.lora_A.weight"],
            sd[f"blocks.0.attn.to_{w}.lora_B.weight"],
            (2.0 if alphas[w] is None else alphas[w]) / 2.0,
        )
        for w in "qkv"
    ]
    fused_delta = _pair(fused, "blocks.0.attn.qkv", 18).delta()
    assert torch.allclose(fused_delta, torch.cat(per_projection, dim=0), rtol=1e-6)

    # The consumed alphas must not resurface as "unused keys" warnings.
    assert not _parse(sd)[1]


def test_fuse_qkv_pads_missing_projections_with_zeros():
    """A q-only attention LoRA lands on the q rows instead of raising KeyError."""
    for present, alphas in ((("q",), None), (("k", "v"), {"k": 4.0, "v": 2.0})):
        sd = _qkv_lora(alphas=alphas, present=present)
        fused = place_lora(sd, ["blocks.0.attn.qkv"], [QKV])
        assert max(a.row + a.rows for a in fused["blocks.0.attn.qkv"]) == 18
        pair = _pair(fused, "blocks.0.attn.qkv", 18)
        # down keeps only the trained ranks; up always spans the full fused qkv height.
        assert pair.down.shape == (2 * len(present), 4)
        assert pair.up.shape == (18, 2 * len(present))

        delta = pair.delta()
        assert delta.shape == (18, 4)
        for i, w in enumerate("qkv"):
            if w in present:
                alpha = 2.0 if alphas is None or alphas.get(w) is None else alphas[w]
                expected = _delta(
                    sd[f"blocks.0.attn.to_{w}.lora_A.weight"],
                    sd[f"blocks.0.attn.to_{w}.lora_B.weight"],
                    alpha / 2.0,
                )
                assert torch.allclose(delta[6 * i : 6 * i + 6], expected, rtol=1e-6)
            else:
                assert torch.equal(delta[6 * i : 6 * i + 6], torch.zeros(6, 4))


def test_fuse_qkv_skips_an_unlayable_subset(caplog):
    """q+k with different output widths: the missing v slice is unknowable.

    Better an explicit warning and untouched keys (reported unused) than a delta
    written to the wrong rows of the fused projection.
    """
    sd = _qkv_lora(present=("q", "k"))
    sd["blocks.0.attn.to_k.lora_B.weight"] = torch.ones(3, 2)
    fused = place_lora(sd, ["blocks.0.attn.qkv"], [QKV])

    assert fused == {}
    assert "skipping that stacking" in caplog.text


@pytest.mark.parametrize(
    "alpha,rank,expected",
    [
        (None, 8, 1.0),   # no alpha key -> ComfyUI's hardcoded 1.0 == rank/rank
        (16.0, 8, 2.0),
        (4.0, 8, 0.5),
        (0.0, 8, 0.0),    # alpha 0 disables the LoRA in ComfyUI too
    ],
)
def test_projection_scale_matches_comfy_alpha_rule(alpha, rank, expected):
    sd = {} if alpha is None else {"x.alpha": torch.tensor(alpha)}
    assert _projection_scale(sd, "x.alpha", rank) == expected


def test_fuse_qkv_is_a_noop_without_qkv_and_does_not_mutate():
    adapters, _ = _parse_lora(
        {"blocks.0.ff.net.0.lora_A.weight": torch.ones(2, 4), "blocks.0.ff.net.0.lora_B.weight": torch.ones(6, 2)}
    )
    snapshot = dict(adapters)
    placed, unused = _place(adapters, lora_names(["blocks.0.attn.qkv"], [QKV]))
    assert placed == {}
    assert unused == ["blocks.0.ff.net.0"]
    assert adapters == snapshot


def test_an_already_fused_projection_is_not_stacked_onto_itself():
    """``...proj.qkv.lora_A`` is not part ``v`` under prefix ``...proj.qk``.

    A spec whose parts are single letters (MOSS-Image's ``q``/``k``/``v``) makes the
    fused name end in a part name; matching parts as substrings re-fused an
    already-fused LoRA into ``...proj.qkqkv``, which no module answers, so attention
    came out untouched while the rest of the LoRA applied.
    """
    sd = {
        "layers.6.proj.qkv.lora_A.weight": torch.ones(2, 4),
        "layers.6.proj.qkv.lora_B.weight": torch.ones(18, 2),
    }
    fused = place_lora(sd, ["layers.6.proj.qkv"], [QKV_LETTERS])

    assert set(fused) == {"layers.6.proj.qkv"}
    assert _pair(fused, "layers.6.proj.qkv", 18).up.shape == (18, 2)


def test_fusion_reads_parts_at_underscore_boundaries_too():
    """sd-scripts spells the parts out with the whole path underscored."""
    sd = {}
    for i, which in enumerate("qkv"):
        sd[f"lora_unet_layers_6_proj_{which}.lora_A.weight"] = torch.ones(2, 4) * i
        sd[f"lora_unet_layers_6_proj_{which}.lora_B.weight"] = torch.ones(6, 2) * i

    fused = place_lora(sd, ["layers.6.proj.qkv"], [QKV_LETTERS])

    assert set(fused) == {"layers.6.proj.qkv"}
    # The three parts are stacked, not summed: down is rank 3 x in, up is 3 x out tall.
    pair = _pair(fused, "layers.6.proj.qkv", 18)
    assert pair.down.shape == (6, 4)
    assert pair.up.shape == (18, 6)


def test_a_lora_naming_a_stacked_layer_whole_and_by_its_blocks_uses_the_whole(caplog):
    """Split *and* fused factors together: restacking one onto the other is a guess."""
    sd = _qkv_lora()
    sd["blocks.0.attn.qkv.lora_A.weight"] = torch.ones(2, 4)
    sd["blocks.0.attn.qkv.lora_B.weight"] = torch.ones(18, 2)

    placed, unused = _place(_parse(sd)[0], lora_names(["blocks.0.attn.qkv"], [QKV]))

    assert placed["blocks.0.attn.qkv"][0] == "blocks.0.attn.qkv"
    assert sorted(unused) == [f"blocks.0.attn.{p}" for p in ("to_k", "to_q", "to_v")]
    assert "whole and by its blocks" in caplog.text


def test_a_lora_spelling_one_layer_two_ways_applies_once(caplog):
    """Both names reach one layer; summing them would double the LoRA."""
    sd = {**_int_lora("blocks.0.out"), **_int_lora("blocks.0.to_out.0")}
    aliases = [Alias(r"(.*)\.out", (r"\1.to_out.0",))]

    placed, unused = _place(_parse(sd)[0], lora_names(["blocks.0.out"], aliases))

    assert len(placed["blocks.0.out"][1]) == 1
    assert len(unused) == 1
    assert "two spellings of blocks.0.out" in caplog.text


# ------------------------------------------------------- SwiGLU gate/up fusion


def _gate_up_lora(
    rank: int = 2,
    in_f: int = 4,
    hidden: int = 6,
    prefix: str = "blocks.0.img_mlp.",
    alphas: dict | None = None,
    present: tuple = ("gate_layer", "proj"),
) -> dict:
    """Separate SwiGLU ``gate_layer``/``proj`` factors, optionally with alphas."""
    keys = {}
    for i, which in enumerate(("gate_layer", "proj")):
        if which not in present:
            continue
        keys[f"{prefix}{which}.lora_A.weight"] = torch.arange(
            rank * in_f, dtype=torch.float32
        ).reshape(rank, in_f) + i
        keys[f"{prefix}{which}.lora_B.weight"] = torch.arange(
            hidden * rank, dtype=torch.float32
        ).reshape(hidden, rank) + 10 * i
        alpha = None if alphas is None else alphas.get(which)
        if alpha is not None:
            keys[f"{prefix}{which}.alpha"] = torch.tensor(float(alpha))
    return keys


def test_fuse_gate_up_builds_a_pair_whose_delta_is_the_stack_of_the_halves():
    """Same contract as qkv, on the ``[gate; up]`` SwiGLU layout."""
    sd = _gate_up_lora()
    fused = place_lora(sd, ["blocks.0.img_mlp.gate_up"], [GATE_UP])

    assert set(fused) == {"blocks.0.img_mlp.gate_up"}
    pair = _pair(fused, "blocks.0.img_mlp.gate_up", 12)
    assert pair.down.shape == (4, 4)  # the rank stack
    assert pair.up.shape == (12, 4)   # block diagonal at each half's row offset

    per_part = [
        _delta(sd[f"blocks.0.img_mlp.{which}.lora_A.weight"],
               sd[f"blocks.0.img_mlp.{which}.lora_B.weight"])
        for which in ("gate_layer", "proj")
    ]
    assert torch.allclose(pair.delta(), torch.cat(per_part, dim=0), rtol=1e-6)


def test_fuse_gate_up_folds_each_part_alpha():
    """The fused rank-4 pair must keep the two parts' own ``alpha/rank`` scales."""
    alphas = {"gate_layer": 8.0, "proj": 1.0}  # rank 2 -> scales 4.0 and 0.5
    sd = _gate_up_lora(alphas=alphas)
    fused = place_lora(sd, ["blocks.0.img_mlp.gate_up"], [GATE_UP])

    per_part = [
        _delta(
            sd[f"blocks.0.img_mlp.{which}.lora_A.weight"],
            sd[f"blocks.0.img_mlp.{which}.lora_B.weight"],
            alphas[which] / 2.0,
        )
        for which in ("gate_layer", "proj")
    ]
    fused_delta = _pair(fused, "blocks.0.img_mlp.gate_up", 12).delta()
    assert torch.allclose(fused_delta, torch.cat(per_part, dim=0), rtol=1e-6)
    assert not _parse(sd)[1]


def test_fuse_gate_up_pads_a_missing_part_with_zeros():
    """A gate-only LoRA lands on the gate half instead of the whole matrix."""
    sd = _gate_up_lora(present=("gate_layer",))
    fused = place_lora(sd, ["blocks.0.img_mlp.gate_up"], [GATE_UP])

    pair = _pair(fused, "blocks.0.img_mlp.gate_up", 12)
    assert pair.down.shape == (2, 4)
    assert pair.up.shape == (12, 2)

    delta = pair.delta()
    assert torch.equal(delta[6:], torch.zeros(6, 4))
    assert torch.allclose(
        delta[:6],
        _delta(
            sd["blocks.0.img_mlp.gate_layer.lora_A.weight"],
            sd["blocks.0.img_mlp.gate_layer.lora_B.weight"],
        ),
        rtol=1e-6,
    )


def test_fuse_gate_up_skips_an_unlayable_subset(caplog):
    """Parts disagreeing on the input dim cannot share one fused ``A``."""
    sd = _gate_up_lora()
    sd["blocks.0.img_mlp.proj.lora_A.weight"] = torch.ones(2, 5)
    fused = place_lora(sd, ["blocks.0.img_mlp.gate_up"], [GATE_UP])

    assert fused == {}
    assert "skipping that stacking" in caplog.text


def test_fuse_gate_up_is_a_noop_for_qkv_factors_and_vice_versa():
    """The two stackings never touch each other's keys."""
    qkv, gate = _qkv_lora(), _gate_up_lora()
    assert place_lora(qkv, ["blocks.0.attn.gate_up"], [GATE_UP]) == {}
    assert place_lora(gate, ["blocks.0.img_mlp.qkv"], [QKV]) == {}


# ----------------------------------------------------------------- apply/undo


class _TinyNet(nn.Module):
    """Two LoRA targets: a projection and an attention layer, both BF16."""

    def __init__(self):
        super().__init__()
        self.proj = QuantizedLinear(4, 6, bias=False)
        self.blocks = nn.ModuleList([nn.Module()])
        self.blocks[0].attn = QuantizedLinear(4, 6, bias=False)
        # Integer-valued weights keep the bf16 add/subtract round-trip exact.
        with torch.no_grad():
            self.proj.weight.fill_(1.0)
            self.blocks[0].attn.weight.fill_(2.0)


def _int_lora(target: str, rank: int = 2, in_f: int = 4, out_f: int = 6) -> dict:
    """A LoRA with integer factors and ``alpha == rank`` (scale exactly 1)."""
    return {
        f"{target}.lora_down.weight": torch.ones(rank, in_f),
        f"{target}.lora_up.weight": torch.ones(out_f, rank),
        f"{target}.alpha": torch.tensor(float(rank)),
    }


def test_bf16_apply_then_undo_restores_weights_bit_exactly():
    model = _TinyNet()
    original = {k: v.clone() for k, v in model.state_dict().items()}

    result = apply_lora_to_model(model, [_int_lora("proj")], [1.0])
    assert result["proj"].mode is LoraMode.BAKED
    assert not torch.equal(model.proj.weight, original["proj.weight"])

    undo_lora_on_model(model, result)
    for key, tensor in model.state_dict().items():
        assert torch.equal(tensor, original[key]), f"{key} not restored exactly"


def test_two_loras_on_one_weight_accumulate_into_a_single_delta():
    model = _TinyNet()
    original = model.proj.weight.clone()

    first, second = _int_lora("proj"), _int_lora("proj")
    result = apply_lora_to_model(model, [first, second], [1.0, 1.0])
    stacked = model.proj.weight.clone()

    # One LoRA with the doubled multiplier is the same delta (both are 1s).
    single = _TinyNet()
    apply_lora_to_model(single, [_int_lora("proj")], [2.0])
    assert torch.equal(stacked, single.proj.weight)

    undo_lora_on_model(model, result)
    assert torch.equal(model.proj.weight, original)


def test_apply_reports_and_skips_unused_keys(caplog):
    model = _TinyNet()
    sd = _int_lora("proj")
    sd["nowhere.at.all.lora_A.weight"] = torch.ones(2, 4)
    sd["nowhere.at.all.lora_B.weight"] = torch.ones(6, 2)

    result = apply_lora_to_model(model, [sd], [1.0])
    assert set(result) == {"proj"}
    assert "unused keys" in caplog.text


# -------------------------------------------------- the model's fusion spec


class _SwigluNet(nn.Module):
    """One fused ``gate_up`` row — the Qwen-Image 2.1 SwiGLU layout."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Module()])
        self.blocks[0].img_mlp = nn.Module()
        self.blocks[0].img_mlp.gate_up = QuantizedLinear(4, 12, bias=False)
        with torch.no_grad():
            self.blocks[0].img_mlp.gate_up.weight.fill_(1.0)


def _peft_gate_up_lora() -> dict:
    """A PEFT-named LoRA on the split SwiGLU halves (gate delta 2, up delta 8)."""
    return {
        "blocks.0.img_mlp.gate_layer.lora_A.default.weight": torch.ones(2, 4),
        "blocks.0.img_mlp.gate_layer.lora_B.default.weight": torch.ones(6, 2),
        "blocks.0.img_mlp.proj.lora_A.default.weight": 2 * torch.ones(2, 4),
        "blocks.0.img_mlp.proj.lora_B.default.weight": 2 * torch.ones(6, 2),
    }


def test_a_declared_fusion_lands_a_split_lora_on_the_fused_weight():
    """PEFT naming + the model's ``gate_up`` spec == the stack of the two halves."""
    model = _SwigluNet()
    original = model.blocks[0].img_mlp.gate_up.weight.clone()

    result = apply_lora_to_model(
        model, [_peft_gate_up_lora()], [1.0], aliases=[GATE_UP]
    )
    assert set(result) == {"blocks.0.img_mlp.gate_up"}
    expected = torch.cat([2 * torch.ones(6, 4), 8 * torch.ones(6, 4)], dim=0)
    assert torch.equal(model.blocks[0].img_mlp.gate_up.weight, original + expected)

    undo_lora_on_model(model, result)
    assert torch.equal(model.blocks[0].img_mlp.gate_up.weight, original)


def test_an_undeclared_fusion_is_not_applied(caplog):
    """A model that runs the split projections must never get its LoRA stacked.

    The spec is opt-in per adapter, so here the factors stay two unmatched names:
    reported, and nothing written to the wrong rows.
    """
    model = _SwigluNet()
    original = model.blocks[0].img_mlp.gate_up.weight.clone()

    result = apply_lora_to_model(model, [_peft_gate_up_lora()], [1.0])
    assert result == {}
    assert torch.equal(model.blocks[0].img_mlp.gate_up.weight, original)
    assert "unused keys" in caplog.text


class _FusedQkvNet(nn.Module):
    """The MOSS-Image block layout: a ``ModuleDict`` holding one already-fused qkv."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Module()])
        self.layers[0].proj = nn.ModuleDict({"qkv": QuantizedLinear(4, 12, bias=False)})
        with torch.no_grad():
            self.layers[0].proj["qkv"].weight.fill_(1.0)


def test_a_lora_naming_the_fused_projection_lands_on_it(caplog):
    """``proj.qkv`` factors plus a ``q``/``k``/``v`` spec must not be restacked.

    The end-to-end form of the bug: the fused name ends in part ``v``, so the parts
    matched inside it and the factors were re-stacked under ``proj.qkqkv``, which no
    module answers — attention silently kept its base weights while the rest of the
    LoRA applied.
    """
    model = _FusedQkvNet()
    original = model.layers[0].proj["qkv"].weight.clone()
    lora = {
        "diffusion_model.layers.0.proj.qkv.lora_A.weight": torch.ones(2, 4),
        "diffusion_model.layers.0.proj.qkv.lora_B.weight": torch.ones(12, 2),
    }

    result = apply_lora_to_model(model, [lora], [1.0], aliases=[QKV_LETTERS])

    assert set(result) == {"layers.0.proj.qkv"}
    assert torch.equal(
        model.layers[0].proj["qkv"].weight, original + 2 * torch.ones(12, 4)
    )
    assert "unused keys" not in caplog.text

    undo_lora_on_model(model, result)
    assert torch.equal(model.layers[0].proj["qkv"].weight, original)


def test_a_stack_short_of_the_fused_height_is_refused():
    """k/v alone cannot say how tall q is; a wrong guess must not shift them onto q."""
    lora = _qkv_lora(out_f=2, prefix="diffusion_model.layers.0.proj.", present=("k", "v"))

    with pytest.raises(ValueError, match="6 rows"):
        apply_lora_to_model(_FusedQkvNet(), [lora], [1.0], aliases=[QKV])


def test_a_refused_lora_leaves_every_layer_untouched():
    """The height check on a later layer refuses before an earlier one is applied."""
    model = _TinyNet()
    lora = {**_int_lora("proj"), **_int_lora("blocks.0.attn", out_f=8)}

    with pytest.raises(ValueError, match="8 rows"):
        apply_lora_to_model(model, [lora], [1.0])

    assert torch.equal(model.proj.weight, torch.ones(6, 4, dtype=model.proj.weight.dtype))


def test_switch_loras_uses_the_model_aliases(tmp_path):
    """The adapter's ``lora_aliases`` is what reaches ``apply_lora_to_model``."""

    class _FusedModel(StubModel):
        lora_aliases = (GATE_UP,)

    model = _FusedModel(lora_dir=str(tmp_path))
    write_safetensors(tmp_path / "peft.safetensors", _peft_gate_up_lora())
    dit = _SwigluNet()
    original = dit.blocks[0].img_mlp.gate_up.weight.clone()

    model.switch_loras(["peft.safetensors:1.0"], dit)
    assert not torch.equal(dit.blocks[0].img_mlp.gate_up.weight, original)

    model.switch_loras(None, dit)
    assert torch.equal(dit.blocks[0].img_mlp.gate_up.weight, original)


def test_apply_with_no_loras_returns_an_empty_result():
    result = apply_lora_to_model(_TinyNet(), [], [])
    assert result == {}
    # Undoing it is a no-op rather than an error.
    undo_lora_on_model(_TinyNet(), result)


# ----------------------------------------------------------- switch_loras()


@pytest.fixture
def switch_model(tmp_path, monkeypatch):
    """A stub adapter over a spy-instrumented apply/undo pair."""
    import thenoise.models.lora_support as model_base

    events = []
    real_apply, real_undo = model_base.apply_lora_to_model, model_base.undo_lora_on_model

    def spy_apply(model, lora_sds, multipliers, **kwargs):
        events.append(("apply", len(lora_sds)))
        return real_apply(model, lora_sds, multipliers, **kwargs)

    def spy_undo(model, result):
        events.append(("undo", None))
        return real_undo(model, result)

    monkeypatch.setattr(model_base, "apply_lora_to_model", spy_apply)
    monkeypatch.setattr(model_base, "undo_lora_on_model", spy_undo)

    model = StubModel(lora_dir=str(tmp_path))
    write_safetensors(tmp_path / "style.safetensors", _int_lora("proj"))
    write_safetensors(tmp_path / "pose.safetensors", _int_lora("blocks.0.attn"))
    return model, events


def test_switch_loras_reuses_the_same_spec_and_undoes_before_reapplying(switch_model):
    model, events = switch_model
    dit = _TinyNet()

    model.switch_loras(["style.safetensors:1.0"], dit)
    model.switch_loras(["style.safetensors:1.0"], dit)
    assert [e[0] for e in events] == ["apply"]  # unchanged spec: not re-applied

    model.switch_loras(["pose.safetensors:1.0"], dit)
    assert [e[0] for e in events] == ["apply", "undo", "apply"]

    # Switching back to base undoes and applies nothing.
    model.switch_loras(None, dit)
    assert [e[0] for e in events] == ["apply", "undo", "apply", "undo"]


def test_a_switch_that_runs_out_of_memory_refuses_the_model_until_a_reload(
    switch_model, monkeypatch
):
    """A half-merged DiT is neither base nor LoRA; nothing may build on it again."""
    import thenoise.models.lora_support as model_base

    model, _events = switch_model
    dit = _TinyNet()
    attempts = []

    def short(*_args, **_kwargs):
        attempts.append(1)
        raise torch.cuda.OutOfMemoryError("no room for the LoRA")

    monkeypatch.setattr(model_base, "apply_lora_to_model", short)

    with pytest.raises(ModelReloadNeeded):
        model.switch_loras(["style.safetensors:1.0"], dit)
    with pytest.raises(ModelReloadNeeded):
        model.switch_loras(["pose.safetensors:1.0"], dit)
    with pytest.raises(ModelReloadNeeded):
        model.switch_loras(None, dit)
    assert len(attempts) == 1, "the refusal leaves the DiT alone"


def test_an_undo_that_runs_out_of_memory_refuses_the_model_too(switch_model, monkeypatch):
    """An interrupted way out corrupts as much as the way in."""
    import thenoise.models.lora_support as model_base

    model, _events = switch_model
    dit = _TinyNet()
    model.switch_loras(["style.safetensors:1.0"], dit)

    def short(*_args, **_kwargs):
        raise torch.cuda.OutOfMemoryError("no room to restore")

    monkeypatch.setattr(model_base, "undo_lora_on_model", short)
    with pytest.raises(ModelReloadNeeded):
        model.switch_loras(["pose.safetensors:1.0"], dit)


@pytest.mark.parametrize(
    "bad,error",
    [("missing.safetensors:1.0", FileNotFoundError), ("tall.safetensors:1.0", ValueError)],
)
def test_a_failed_switch_does_not_leave_a_stale_record(switch_model, tmp_path, bad, error):
    """After a failed switch, the previous set is applied again when asked for and
    never undone twice."""
    model, _ = switch_model
    write_safetensors(tmp_path / "tall.safetensors", _int_lora("proj", out_f=8))
    dit = _TinyNet()
    original = dit.proj.weight.clone()

    model.switch_loras(["style.safetensors:1.0"], dit)
    styled = dit.proj.weight.clone()
    with pytest.raises(error):
        model.switch_loras([bad], dit)

    model.switch_loras(["style.safetensors:1.0"], dit)
    assert torch.equal(dit.proj.weight, styled)
    model.switch_loras(None, dit)
    assert torch.equal(dit.proj.weight, original)


def test_switch_loras_restores_the_base_weights(switch_model):
    model, _ = switch_model
    dit = _TinyNet()
    original = dit.proj.weight.clone()

    model.switch_loras(["style.safetensors:1.0"], dit)
    assert not torch.equal(dit.proj.weight, original)
    model.switch_loras(None, dit)
    assert torch.equal(dit.proj.weight, original)


def test_switch_loras_honours_the_model_aliases(tmp_path):
    """A diffusers-named Flux.2 LoRA lands on this repo's module names."""

    class _FluxKeyMapModel(StubModel):
        # The real Flux Klein aliases.
        lora_aliases = FluxKleinModel.lora_aliases

    model = _FluxKeyMapModel(lora_dir=str(tmp_path))

    class _Fluxish(nn.Module):
        def __init__(self):
            super().__init__()
            self.single_blocks = nn.ModuleList([nn.Module()])
            self.single_blocks[0].linear1 = QuantizedLinear(4, 6, bias=False)
            with torch.no_grad():
                self.single_blocks[0].linear1.weight.fill_(1.0)

    dit = _Fluxish()
    base = torch.ones(6, 4)
    # Saved with the ComfyUI names (single_transformer_blocks/attn.to_qkv_mlp_proj).
    write_safetensors(
        tmp_path / "comfy.safetensors",
        _int_lora("single_transformer_blocks.0.attn.to_qkv_mlp_proj"),
    )

    model.switch_loras(["comfy.safetensors:1.0"], dit)
    assert not torch.equal(dit.single_blocks[0].linear1.weight, base)

    model.switch_loras(None, dit)
    assert torch.equal(dit.single_blocks[0].linear1.weight, base)


def test_switch_loras_without_a_lora_dir_does_not_apply():
    model = StubModel(lora_dir=None)
    dit = _TinyNet()
    original = dit.proj.weight.clone()

    model.switch_loras(["style.safetensors:1.0"], dit)
    assert torch.equal(dit.proj.weight, original)


# ----------------------------------------------- combining several LoRAs


def test_combine_sums_several_loras_on_one_target():
    """The combined pair's delta is the sum of the individual scaled deltas."""
    torch.manual_seed(0)
    adapters = [
        LowRank(0, torch.randn(2, 8), torch.randn(6, 2), 1.0),
        LowRank(0, torch.randn(4, 8), torch.randn(6, 4), 0.25),
    ]
    combined = _combine(adapters, 6)
    assert combined.down.shape == (6, 8)
    assert combined.up.shape == (6, 6)
    assert torch.allclose(
        combined.delta(),
        sum(_delta(a.down, a.up, a.scale) for a in adapters),
        rtol=2e-2,
        atol=2e-2,
    )


def test_combine_passes_a_single_unscaled_pair_through():
    """No alpha, full strength: the factors reach the layer bit-identically."""
    down, up = torch.randn(3, 8), torch.randn(6, 3)
    combined = _combine([LowRank(0, down, up, 1.0)], 6)
    assert combined.down is down
    assert combined.up is up


# ---------------------------------------------------------------------- LoKr


def _lokr(target: str, w1, w2=None, w2_a=None, w2_b=None, alpha=None) -> dict:
    """A LyCORIS LoKr module: ``w2`` whole, or decomposed as ``w2_a @ w2_b``."""
    sd = {f"{target}.lokr_w1": w1}
    if w2 is not None:
        sd[f"{target}.lokr_w2"] = w2
    else:
        sd[f"{target}.lokr_w2_a"], sd[f"{target}.lokr_w2_b"] = w2_a, w2_b
    if alpha is not None:
        sd[f"{target}.alpha"] = torch.tensor(float(alpha))
    return sd


@pytest.mark.parametrize(
    "factors,scale",
    [
        ({"w2_a": torch.ones(3, 1), "w2_b": torch.ones(1, 2), "alpha": 2.0}, 2.0),
        ({"w2": torch.ones(3, 2), "alpha": 4.0}, 1.0),  # stored whole: alpha is ignored
    ],
    ids=["decomposed", "whole"],
)
def test_lokr_bakes_the_scaled_kronecker_product_and_undoes_it(factors, scale):
    """``alpha / rank`` applies only to a decomposed side, as LyCORIS defines it."""
    model = _TinyNet()
    original = model.proj.weight.clone()
    w1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    w2 = factors["w2"] if "w2" in factors else factors["w2_a"] @ factors["w2_b"]

    result = apply_lora_to_model(model, [_lokr("proj", w1, **factors)], [0.5])
    assert result["proj"].mode is LoraMode.BAKED
    assert torch.equal(model.proj.weight, original + 0.5 * scale * torch.kron(w1, w2))

    undo_lora_on_model(model, result)
    assert torch.equal(model.proj.weight, original)


@pytest.mark.parametrize("lora_rows", ["overlapping", "own"])
@pytest.mark.parametrize("w1_shape", [(2, 3), (3, 2)])
@pytest.mark.parametrize("decomposed", [True, False], ids=["decomposed", "whole"])
def test_lokr_runtime_branch_and_row_norms_are_exact(w1_shape, decomposed, lora_rows):
    """Beside a plain LoRA, on its own rows or sharing them, without building the delta."""
    torch.manual_seed(0)
    w1 = torch.randn(*w1_shape)
    w2_up, w2_down = (torch.randn(4, 2), torch.randn(2, 5)) if decomposed else (torch.randn(4, 5), None)
    w2 = w2_up if w2_down is None else w2_up @ w2_down
    out, cols = w1_shape[0] * 4 + 2, w1_shape[1] * 5
    lora_height = out if lora_rows == "overlapping" else 2
    lora = LowRank(0, torch.randn(3, cols), torch.randn(lora_height, 3), 0.5)
    adapters = _combine([Kron(2, w1, w2_up, w2_down, 1.0), lora], out)
    assert isinstance(adapters, AdapterSum)

    expected = torch.zeros(out, cols)
    expected[:lora_height] = _delta(lora.down, lora.up, lora.scale)
    expected[2:] += torch.kron(w1, w2)
    assert torch.allclose(adapters.delta(), expected, atol=1e-5)
    assert torch.allclose(adapters.row_sq(), expected.pow(2).sum(dim=1), rtol=1e-4)
    x = torch.randn(3, 7, cols)
    branch = adapters.runtime_branch(torch.device("cpu"), torch.float32)
    assert torch.allclose(branch(x), x @ expected.t(), atol=1e-4)
    assert branch(torch.randn(0, cols)).shape == (0, out)
    with pytest.raises(RuntimeError):  # a branch built for another width, as F.linear does
        branch(torch.randn(3, 2 * cols))


@pytest.mark.parametrize("present", [("q", "k", "v"), ("q", "v"), ("q", "k")])
def test_a_split_lokr_lands_on_its_rows_of_the_fused_projection(present):
    model = _FusedQkvNet()
    original = model.layers[0].proj["qkv"].weight.clone()
    w1 = torch.ones(2, 2)
    parts = {p: torch.full((2, 2), float(i + 1)) for i, p in enumerate("qkv")}
    sd = {}
    for p in present:
        sd.update(_lokr(f"layers.0.proj.{p}", w1, parts[p]))

    result = apply_lora_to_model(model, [sd], [1.0], aliases=[QKV_LETTERS])

    assert set(result) == {"layers.0.proj.qkv"}
    # A skipped part's rows are left alone.
    expected = torch.cat([
        torch.kron(w1, w2) if p in present else torch.zeros(4, 4) for p, w2 in parts.items()
    ])
    assert torch.equal(model.layers[0].proj["qkv"].weight, original + expected)


@pytest.mark.parametrize(
    "extra,named",
    [
        ({"proj.lokr_t2": torch.ones(1, 1, 1, 1)}, "proj.lokr_t2"),
        ({"proj.dora_scale": torch.ones(6, 1)}, "proj.dora_scale"),
        ({"proj.lokr_w2_b": torch.ones(1, 2, 3, 3)}, "proj.lokr_w2_b"),
    ],
    ids=["tucker", "dora", "conv"],
)
def test_a_lokr_it_cannot_rebuild_exactly_is_reported_unused(extra, named, caplog):
    """Tucker, DoRA and conv LoKrs are not guessed at: nothing lands, the keys are named."""
    model = _TinyNet()
    original = model.proj.weight.clone()
    sd = _lokr("proj", torch.ones(2, 2), w2_a=torch.ones(3, 1), w2_b=torch.ones(1, 2))
    sd.update(extra)

    assert apply_lora_to_model(model, [sd], [1.0]) == {}
    assert torch.equal(model.proj.weight, original)
    assert named in caplog.text


def test_a_module_carrying_a_lora_and_a_lokr_applies_the_lora_once(caplog):
    """Two formats on one module would double it; the LoRA is kept, with its alpha."""
    model = _TinyNet()
    original = model.proj.weight.clone()
    lora = {**_int_lora("proj"), "proj.alpha": torch.tensor(1.0)}
    sd = {**lora, **_lokr("proj", torch.ones(2, 2), w2_a=torch.ones(3, 1), w2_b=torch.ones(1, 2))}

    result = apply_lora_to_model(model, [sd], [1.0])

    assert result["proj"].mode is LoraMode.BAKED
    expected = _delta(lora["proj.lora_down.weight"], lora["proj.lora_up.weight"], 1.0 / 2)
    assert torch.allclose(model.proj.weight, original + expected)
    assert "two formats" in caplog.text


# ----------------------------------------------------------- dense addends


class _Islands(nn.Module):
    """A trunk's FP32 islands: a projection, a head with a bias, and a norm."""

    def __init__(self):
        super().__init__()
        self.projection = Fp32Linear(4, 6, bias=True)
        self.head = Fp32Linear(6, 8, bias=True)
        self.norm = RMSNorm(6)


def _diffs():
    torch.manual_seed(3)
    return {
        "projection.diff": torch.randn(6, 4),
        "head.diff": torch.randn(8, 6),
        "head.diff_b": torch.randn(8),
        "norm.diff": torch.randn(6),
    }


def test_diff_and_diff_b_parse_as_one_addend():
    w, b = torch.randn(6, 4), torch.randn(6)
    adapters, rest = _parse({"head.diff": w, "head.diff_b": b})
    assert not rest
    (dense,) = adapters["head"]
    assert isinstance(dense, Dense)
    assert dense.weight is w and dense.bias is b


def test_a_bias_addend_alone_is_still_an_addend():
    b = torch.randn(8)
    adapters, rest = _parse({"head.diff_b": b})
    assert not rest
    (dense,) = adapters["head"]
    assert dense.weight is None and dense.bias is b


def _islands_with_originals(tmp_path):
    """An islands model whose loader recorded its originals, as every real load does.

    Dense addends and weight patches are undone only by reloading those originals,
    so a test of them needs the provenance the production route gives.
    """
    model = _Islands()
    original = {n: p.detach().clone() for n, p in model.named_parameters()}
    path = write_safetensors(tmp_path / "islands.safetensors", original)
    model._lora_restore_map = {
        name: (path, f"{name}.weight") for name in ("projection", "head", "norm")}
    return model, original


def test_addends_apply_across_the_islands_and_undo(tmp_path):
    model, original = _islands_with_originals(tmp_path)
    sd = _diffs()

    result = apply_lora_to_model(model, [sd])

    assert all(u.mode is LoraMode.RELOADED for u in result.values())
    assert torch.equal(model.projection.weight,
                       original["projection.weight"] + sd["projection.diff"])
    assert torch.equal(model.head.weight,
                       original["head.weight"] + sd["head.diff"])
    assert torch.equal(model.head.bias, original["head.bias"] + sd["head.diff_b"])
    assert torch.equal(model.norm.weight, original["norm.weight"] + sd["norm.diff"])

    undo_lora_on_model(model, result)
    for name, param in model.named_parameters():
        # Undo reloads the recorded originals: bit-exact, not approximate.
        assert torch.equal(param, original[name]), name


def test_a_pair_and_an_addend_compose_on_one_layer():
    """One adapter file carries both forms on one target; neither read is dropped."""
    down, up = torch.ones(2, 6), torch.full((8, 2), 2.0)
    dense = torch.randn(8, 6)
    adapters, rest = _parse({"head.lora_A.weight": down, "head.lora_B.weight": up,
                             "head.diff": dense})
    assert not rest
    assert [type(a).__name__ for a in adapters["head"]] == ["LowRank", "Dense"]


def test_strength_scales_the_addend_alongside_the_factor_pair(tmp_path):
    model, original = _islands_with_originals(tmp_path)
    down, up = torch.ones(2, 6), torch.full((8, 2), 2.0)
    dense = torch.randn(8, 6)
    sd = {"head.lora_A.weight": down, "head.lora_B.weight": up, "head.diff": dense}

    apply_lora_to_model(model, [sd], [0.5])

    assert torch.allclose(model.head.weight,
                          original["head.weight"] + 0.5 * ((up @ down) + dense))


def test_strength_scales_vector_weights_and_biases_too(tmp_path):
    model, original = _islands_with_originals(tmp_path)
    norm_diff = torch.full((6,), 1.0)
    head_bias_diff = torch.full((8,), 2.0)

    apply_lora_to_model(model, [{"norm.diff": norm_diff,
                                 "head.diff_b": head_bias_diff}], [0.25])

    assert torch.equal(model.norm.weight, original["norm.weight"] + 0.25 * norm_diff)
    assert torch.equal(model.head.bias, original["head.bias"] + 0.25 * head_bias_diff)


def test_a_vector_addend_does_not_land_on_a_matrix_layer(tmp_path):
    model, _ = _islands_with_originals(tmp_path)
    # A vector of the wrong height fails the row check every adapter passes.
    with pytest.raises(ValueError, match="rows"):
        apply_lora_to_model(model, [{"head.diff": torch.randn(6)}])
    # One of the matching height would broadcast across every row: the only
    # guard for that is the dimension check.
    with pytest.raises(ValueError, match="dense addend"):
        apply_lora_to_model(model, [{"head.diff": torch.randn(8)}])
    with pytest.raises(ValueError, match="dense addend"):
        apply_lora_to_model(model, [{"norm.diff": torch.randn(6, 6)}])


def test_a_dense_addend_refuses_only_for_lack_of_an_original():
    """An addend is a kind any carrier takes; the refusal it can earn is provenance."""
    model = _TinyNet()
    with pytest.raises(ValueError, match="reloading"):
        apply_lora_to_model(model, [{"proj.diff": torch.randn(6, 4)}])


def test_a_norm_refuses_a_factor_pair():
    model = _Islands()
    with pytest.raises(ValueError, match="carries"):
        apply_lora_to_model(model, [{"norm.lora_A.weight": torch.ones(2, 6),
                                      "norm.lora_B.weight": torch.ones(6, 2)}])


# -------------------------------------------------------------- weight patches


def test_whole_weights_parse_as_replacements():
    """A whole weight becomes one once the model says the name is a carrier layer."""
    w, b = torch.randn(6, 4), torch.randn(6)
    adapters, rest = _parse({"projection.weight": w, "projection.bias": b},
                            lora_names(["projection", "head", "norm"]))
    assert not rest
    (repl,) = adapters["projection"]
    assert isinstance(repl, Replacement)
    assert repl.weight is w and repl.bias is b


def test_a_whole_weight_that_names_no_layer_stays_unused():
    """A checkpoint handed to the loader states no carrier layer, so nothing lands."""
    key = "vae.decoder.conv.weight"
    adapters, rest = _parse({key: torch.randn(4, 4)},
                            lora_names(["projection", "head", "norm"]))
    assert adapters == {}
    assert rest == [key]


def test_a_whole_weight_arrives_under_any_spelling_of_the_layer():
    w = torch.randn(6, 4)
    adapters, rest = _parse({"diffusion_model.projection.weight": w},
                            lora_names(["projection"]))
    assert not rest
    assert isinstance(adapters["diffusion_model.projection"][0], Replacement)


def test_replacements_write_the_layer_and_undo_restores(tmp_path):
    model, original = _islands_with_originals(tmp_path)
    sd = {
        "projection.weight": torch.randn(6, 4),
        "projection.bias": torch.randn(6),
        "head.weight": torch.randn(8, 6),
        "head.bias": torch.randn(8),
        "norm.weight": torch.rand(6) + 0.5,
    }

    result = apply_lora_to_model(model, [sd])

    for name, value in sd.items():
        module = model.get_submodule(name.rsplit(".", 1)[0])
        live = module.weight if name.endswith(".weight") else module.bias
        assert torch.equal(live, value.to(live)), name

    undo_lora_on_model(model, result)
    for name, param in model.named_parameters():
        assert torch.equal(param, original[name]), name


def test_a_replacement_is_whole_at_any_strength(tmp_path):
    model, _ = _islands_with_originals(tmp_path)
    value = torch.randn(6, 4)

    apply_lora_to_model(model, [{"projection.weight": value}], [0.5])

    assert torch.equal(model.projection.weight, value.to(model.projection.weight))


def test_a_replacement_shape_must_be_the_layers_exactly(tmp_path):
    model, _ = _islands_with_originals(tmp_path)
    with pytest.raises(ValueError, match="replacement"):
        apply_lora_to_model(model, [{"projection.weight": torch.randn(6, 5)}])
    with pytest.raises(ValueError, match="replacement"):
        apply_lora_to_model(model, [{"projection.bias": torch.randn(6, 1)}])


def test_a_quantized_layer_refuses_a_replacement():
    model = _TinyNet()
    with pytest.raises(ValueError, match="carries"):
        apply_lora_to_model(model, [{"proj.weight": torch.randn(6, 4)}])


def test_a_refusal_changes_no_layer_at_all(tmp_path):
    """Kinds are judged before any weight is touched: half a patch is no patch."""
    model = _Islands()
    model.fc = QuantizedLinear(6, 8, bias=False)
    original = {n: p.detach().clone() for n, p in model.named_parameters()}
    path = write_safetensors(tmp_path / "islands.safetensors", original)
    model._lora_restore_map = {
        name: (path, f"{name}.weight") for name in ("projection", "head", "norm")}

    with pytest.raises(ValueError, match="carries"):
        apply_lora_to_model(model, [{"projection.weight": torch.randn(6, 4),
                                      "fc.weight": torch.randn(8, 6)}])

    for name, param in model.named_parameters():
        assert torch.equal(param, original[name]), name


def test_two_weight_patches_may_not_state_one_layer():
    with pytest.raises(ValueError, match="two weight patches"):
        apply_lora_to_model(_Islands(), [{"projection.weight": torch.randn(6, 4)},
                                          {"projection.weight": torch.randn(6, 4)}])


def test_a_part_that_states_needs_a_recorded_original():
    """No provenance, no patch: addends and replacements refuse before any weight
    is touched, instead of tracking an approximation of what to undo."""
    model = _Islands()
    original = {n: p.detach().clone() for n, p in model.named_parameters()}
    with pytest.raises(ValueError, match="reloading"):
        apply_lora_to_model(model, [{"projection.diff": torch.randn(6, 4)}])
    with pytest.raises(ValueError, match="reloading"):
        apply_lora_to_model(model, [{"head.weight": torch.randn(8, 6)}])
    for name, param in model.named_parameters():
        assert torch.equal(param, original[name]), name


def test_a_stated_weight_is_restored_from_its_own_file(tmp_path):
    """With a recorded original, apply copies and reload undoes — both bit-exact."""
    model = _Islands()
    original = {n: p.detach().clone() for n, p in model.named_parameters()}
    path = write_safetensors(tmp_path / "base.safetensors", original)
    model._lora_restore_map = {name: (path, f"{name}.weight")
                               for name in ("projection", "head", "norm")}
    value = torch.randn(6, 4)

    result = apply_lora_to_model(model, [{"projection.weight": value}])

    assert result["projection"].checkpoint == path
    assert result["projection"].factors is None  # the file holds the undo, not the RAM
    assert torch.equal(model.projection.weight, value)

    undo_lora_on_model(model, result)
    assert torch.equal(model.projection.weight, original["projection.weight"])


def test_a_stated_norm_scale_is_restored_from_its_own_file(tmp_path):
    model = _Islands()
    original = model.norm.weight.detach().clone()
    path = write_safetensors(tmp_path / "base.safetensors",
                             {n: p.detach().clone() for n, p in model.named_parameters()})
    model._lora_restore_map = {"norm": (path, "norm.weight")}
    value = torch.rand(6) + 1.0

    result = apply_lora_to_model(model, [{"norm.weight": value}])

    assert torch.equal(model.norm.weight, value)

    undo_lora_on_model(model, result)
    assert torch.equal(model.norm.weight, original)


def test_a_checkpoint_handed_to_the_lora_loader_replaces_nothing():
    """A whole checkpoint is all whole weights; none of its names reach a carrier."""
    model = _Islands()
    original = {n: p.detach().clone() for n, p in model.named_parameters()}

    result = apply_lora_to_model(
        model,
        [{"vae.encoder.0.weight": torch.randn(3, 3),
          "text_model.embed_tokens.weight": torch.randn(9, 6),
          "unrelated.head.weight": torch.randn(4, 4)}],
    )

    assert result == {}
    for name, param in model.named_parameters():
        assert torch.equal(param, original[name]), name
