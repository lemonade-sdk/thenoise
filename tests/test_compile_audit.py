"""The ``compile_audit``: every contracted block, counted against its baseline.

The runtime compile is lenient (``thenoise.utils.block_compile``); the
contract lives here. Each bench fixture (``bench-scripts/``) builds one real
block with the inputs its model would hand it; the run is captured eager and
the captured call traced with ``explain``, which counts graph breaks instead
of failing on them. Measured must equal the count the site declared.

Run near release: ``pytest --compile-audit`` builds production-width blocks,
minutes and RAM the standard suite has no reason to pay. The map check at
the bottom needs neither and always runs.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

from conftest import assert_breaks_as_declared, capture_region_calls
from thenoise.utils.block_compile import REGIONS

_BENCH = Path(__file__).resolve().parents[1] / "bench-scripts"


def _bench(name: str):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _BENCH / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# bench, model, block-or-op, the regions the run must account for. Regions
# called as plain methods (not ``nn.Module.__call__``) cannot be captured on
# their own: they sit inside the trace of the region that calls them, so that
# proof needs their declared count to be 0.
#
# Runs are the plain scenario: a baseline pins each region's canonical shape,
# not fragmentation conditional on how a caller invokes it.
AUDITS = [
    ("block_bench", "ltx", "av",
     ["thenoise.dit.ltx_video.transformer._AVBlock.forward"]),
    ("block_bench", "zimage", "layer",
     ["thenoise.dit.lumina.models.LuminaTransformerBlock.forward"]),
    ("block_bench", "moss_image", "joint",
     ["thenoise.dit.moss_image.models.Block.forward"]),
    ("block_bench", "krea2", "block",
     ["thenoise.dit.krea2.mmdit.SingleStreamBlock.forward"]),
    ("block_bench", "fibo2", "perceiver",
     ["thenoise.dit.fibo2.models.PerceiverLayer.forward"]),
    ("block_bench", "fibo2", "block",
     ["thenoise.dit.fibo2.models.Block.forward"]),
    ("block_bench", "anima", "block",
     ["thenoise.dit.anima.models.Block.forward"]),
    ("block_bench", "wan22", "block",
     ["thenoise.dit.wan_video.model.WanNativeBlock.forward"]),
    ("block_bench", "ideogram46", "joint",
     ["thenoise.dit.ideogram46.models.TransformerBlock.forward"]),
    ("block_bench", "h3_image", "block",
     ["thenoise.dit.h3.trunk.DiTBlock.forward"]),
    ("block_bench", "flux3", "joint",
     ["thenoise.dit.flux3.models.Block.forward"]),
    ("block_bench", "qwen_image", "block",
     ["thenoise.dit.qwen_image.models.QwenImageTransformerBlock.forward"]),
    ("block_bench", "flux2_klein9b", "double",
     ["thenoise.dit.flux2.models.DoubleStreamBlock.forward"]),
    ("block_bench", "flux2_klein9b", "single",
     ["thenoise.dit.flux2.models.SingleStreamBlock.forward"]),
    ("block_bench", "hunyuan3d21", "block",
     ["thenoise.dit.hunyuan3d21.models.ShapeBlock.forward"]),
    ("block_bench", "qwen_image21", "block",
     ["thenoise.dit.qwen_image21.models.QwenImage21TransformerBlock.forward"]),
    ("vae_bench", "h3_image", "decode",
     ["thenoise.vae.h3.TransformerBlock.forward",
      "thenoise.vae.h3.TransformerBlock.post_attention",
      "thenoise.vae.h3.Attention.rotate"]),
]

AUDIT_TOKENS = 1024          # the audit counts structure, not throughput


def _case(bench_name: str, model: str, block: str, tokens: int):
    bench = _bench(bench_name)
    if bench_name == "block_bench":
        fixture = next(f for f in bench.FIXTURES
                       if f.model == model and f.block == block)
        ctx = bench.Ctx(device="cpu", txt=64, refs=0)
        return fixture.build(ctx, tokens, "plain")
    fixture = next(f for f in bench.FIXTURES if f.model == model and block in f.ops)
    ctx = bench.Ctx(device="cpu")
    res = bench.Res(256, 256)
    return (fixture.build(ctx, res, block, frames=5) if fixture.temporal
            else fixture.build(ctx, res, block))


@pytest.mark.compile_audit
@pytest.mark.parametrize("bench_name, model, block, regions", AUDITS,
                         ids=[f"{m}/{b}" for _, m, b, _ in AUDITS])
def test_breaks_match_the_declared_baseline(monkeypatch, bench_name, model, block, regions):
    case = _case(bench_name, model, block, AUDIT_TOKENS)
    captured = capture_region_calls(case.run)
    assert captured, f"{model}/{block} reached no compile_block region"

    # A claimed region the hook never saw was called as a plain method: its
    # proof is being inside the zero-break trace of the region that calls it.
    for key in (k for k in regions if k not in captured):
        assert REGIONS[key] == 0, (
            f"{key} can only be proven inside another region's trace, which requires breaks=0")

    for module, args, kwargs in captured.values():
        assert_breaks_as_declared(monkeypatch, module, args, kwargs)


def test_every_contracted_region_has_an_audit_plan():
    """Every ``breaks=0`` region is claimed by an audit above, and no claim
    points at a region that no longer exists. Cheap enough for the standard
    suite: it imports the decorated modules, it builds nothing."""
    import pkgutil

    import thenoise.dit
    import thenoise.vae

    for pkg in (thenoise.dit, thenoise.vae):
        for info in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
            importlib.import_module(info.name)

    strict = {key for key, breaks in REGIONS.items() if breaks == 0}
    claimed = {key for _, _, _, regions in AUDITS for key in regions}
    assert strict <= claimed, f"contracted without a plan: {sorted(strict - claimed)}"
    assert claimed <= set(REGIONS), f"plan for a region that no longer exists: {sorted(claimed - set(REGIONS))}"
