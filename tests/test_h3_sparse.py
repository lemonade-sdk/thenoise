"""Sol attention on the trunk: when a run uses it, what it is called with, and whether the
operands that reach the kernel are the ones the dense path would have been handed.

The kernel itself is not here: it is a compiled GPU thing, and every assertion below holds
without it. What is worth pinning weightlessly is the policy — the sinks, the refusals —
and the two things a branch in the middle of every block's attention could silently break:
that dense still gets head-major operands, and that the sparse branch rotates its queries
the same way from a table shaped for the other order.
"""
from __future__ import annotations

from typing import Optional

import pytest
import torch

import thenoise.dit.h3.av as av
import thenoise.dit.h3.trunk as trunk
import thenoise.utils.sol_attention as sol
from test_dit_h3_av import _av_dit, _av_layout, _run
from thenoise.dit.h3.layout import Layout
from thenoise.dit.h3.sparse import (ORDER_REFRESH, STILL_ORDER_REFRESH, STILL_WINDOW, TAU,
                                    TOKEN_AUG, TOPK, WINDOW, SolAttention, sol_plan,
                                    sol_sinks, window_sigmas)
from thenoise.utils.optimizations import SPARSE_ATTENTION, set_run
from thenoise.utils.sol_attention import (BLOCK, MIN_TOKENS, TOKEN_AUG_MAX,
                                          route, routing_unavailable)
from conftest import kernels_at

#: A box's verdict is memoized on the device, so these are hashable; nothing here needs a
#: CUDA build, which is why they are not torch devices.
CUDA = "cuda"
CPU = "cpu"
#: The trunk width these plans are written for; which widths a device has is the patched
#: kernel's answer, not a number this module gates on.
HEAD_WIDTH = 128
#: A schedule 20 steps deep, descending, which is what the window percents are read on.
SCHEDULE = torch.linspace(1.0, 0.0, 20)


def _lay(**over) -> Layout:
    """A packing wide enough to matter: prompt, two keyframes, audio, video."""
    opts = dict(text_len=200, latent_t=4, latent_h=8, latent_w=8, audio_t=7,
                keyframes=[0, 12])
    return Layout.av(**{**opts, **over})


@pytest.fixture(autouse=True)
def _gate_small_enough(monkeypatch):
    """A test pack is a few hundred rows, so the crossover is lowered out of the way.

    Refusing it is a case of its own, and it reads the patched value so the gate itself is
    still what is being exercised.
    """
    monkeypatch.setattr(sol, "MIN_TOKENS", 8)


@pytest.fixture(autouse=True)
def _no_stale_hw_verdict():
    """The hardware verdict is memoized, so a patched kernel must not inherit an answer."""
    routing_unavailable.cache_clear()


@pytest.fixture(autouse=True)
def _sparse_permitted():
    """These plans assume a run that permits routing; refusal is a case of its own."""
    set_run((SPARSE_ATTENTION,))


@pytest.fixture
def kernel_present(monkeypatch):
    monkeypatch.setattr(sol, "available", kernels_at(HEAD_WIDTH))


def _plan(**over) -> Optional[SolAttention]:
    """The plan for a run that passes every gate, with these few details changed."""
    lay = over.pop("layout", _lay())
    args = dict(layout=lay, tokens=lay.seq_len, dtype=torch.bfloat16, device=CUDA,
                head_dim=HEAD_WIDTH, sigma=float(SCHEDULE[5]), sample_sigmas=SCHEDULE)
    return sol_plan(**{**args, **over})


# ---------------------------------------------------------------- sink policy


def test_every_row_before_the_video_is_exact_kv_and_the_audio_rows_run_dense():
    lay = _lay()
    exact, dense_rows = sol_sinks(lay)
    assert exact == (0, -(-lay.video_span[0] // BLOCK))
    assert dense_rows == (lay.audio_span[0] // BLOCK, exact[1])
    # The exact range is whole blocks and reaches into the block holding the video's own
    # first rows: conditioning that shares a block with the target is not left pooled.
    assert exact[1] * BLOCK >= lay.video_span[0]


def test_a_still_protects_its_prefix_without_any_audio_rows():
    lay = Layout.image(text_len=300, latent_h=64, latent_w=64)
    exact, dense_rows = sol_sinks(lay)
    assert lay.audio_span is None
    assert exact == (0, -(-lay.video_span[0] // BLOCK))
    assert dense_rows == exact


def test_the_audio_query_rows_can_be_asked_for_apart_from_the_prefix():
    lay = _lay()
    assert sol_sinks(lay, audio_rows_dense=False) == (sol_sinks(lay)[0], (0, 0))


def test_a_packing_that_starts_with_the_video_has_nothing_to_protect():
    class NoPrefix:
        video_span = (0, 640)
        audio_span = None

    assert sol_sinks(NoPrefix()) == ((0, 0), (0, 0))


# ------------------------------------------------------------------- the window


def test_the_window_is_read_on_the_schedule_the_run_is_stepping_through():
    for window in [(0.2, 1.0), (0.35, 0.8), WINDOW]:
        high, low = window_sigmas(SCHEDULE, window)
        last = SCHEDULE.shape[0] - 1
        assert high == pytest.approx(float(SCHEDULE[round(window[0] * last)]))
        assert low == pytest.approx(float(SCHEDULE[round(window[1] * last)]))
        assert high >= low


def test_every_step_of_a_run_is_routed(kernel_present):
    """No dense warm-up: the shipped window spans the schedule, so a run's first and last
    sigma both get a plan.

    The earliest steps used to be held dense because a run decides its structure there. That
    is not something a per-call metric can weigh -- comparing pixels against a reference that
    has already diverged cannot rank a step that changes what the clip is about -- so it went
    on a blind same-seed A/B, and it is the largest speed item left in attention.
    """
    for sigma in SCHEDULE.tolist():
        assert _plan(sigma=sigma) is not None


def test_a_sigma_outside_the_window_it_is_handed_keeps_the_step_dense(kernel_present):
    """The exclusion no shipped window exercises (the clip's spans the schedule) and the
    stills' warm-up rides on: ``sol_plan`` obeys the window the caller passes. Which windows
    exist to pass is the constants' business, not this test's.
    """
    top = float(SCHEDULE[0])
    assert _plan(sigma=top, window=(0.15, 1.0)) is None
    assert _plan(sigma=top, window=(0.0, 1.0)) is not None


def test_a_two_step_schedule_leaves_every_step_inside_the_window():
    """Two sigmas are one step: there is no early part of it to hold dense.

    The window protects the first fraction of a run, and a run this short has nothing to
    protect — the endpoints meet, so nothing is excluded rather than everything.
    """
    assert window_sigmas(torch.tensor([1.0, 0.0])) == (1.0, 0.0)


# ------------------------------------------------------------ the still's own knobs

_STILL = dict(text_len=300, latent_h=64, latent_w=64)


def test_a_still_routes_its_target_behind_an_exact_prompt_prefix(kernel_present):
    """Sinks from the packing: prompt rows exact, target grouped beyond."""
    lay = Layout.image(**_STILL)
    plan = _plan(layout=lay)
    assert plan is not None
    assert plan.sink_blocks == (0, -(-lay.video_span[0] // BLOCK))
    assert plan.key_order_from == plan.sink_blocks[1] * BLOCK


# ------------------------------------------------------------------- the gate


def test_a_long_bf16_clip_on_a_gpu_with_the_kernel_goes_sparse(kernel_present):
    sinks, dense_rows = sol_sinks(_lay())
    assert _plan() == SolAttention(TAU, TOKEN_AUG, sinks, dense_rows,
                                   topk_ratio=TOPK, key_order_from=sinks[1] * BLOCK,
                                   sigma=float(SCHEDULE[5]), order_refresh=ORDER_REFRESH)


def test_grouping_starts_where_the_sinks_stop(kernel_present):
    """A sink range names rows by position and a row order moves rows, so the two only agree
    while the protected prefix keeps its places: grouping begins at the first row past it.

    Below that row the kernel reorders queries as well as keys, which is also why a query sink
    cannot protect a video row by range -- it would name whatever landed there.
    """
    lay = _lay()
    sinks, _ = sol_sinks(lay)
    plan = _plan(layout=lay)
    assert plan.key_order_from == sinks[1] * BLOCK
    assert plan.key_order_from >= lay.video_span[0]
    assert plan.token_aug == 0


def test_fp16_operands_go_sparse_too(kernel_present):
    # Every weight mode this engine runs computes in bf16 or fp16, so an int8-convrot
    # trunk arrives here the same way a bf16 one does.
    assert _plan(dtype=torch.float16) is not None


@pytest.mark.parametrize("change, why", [
    (dict(tokens=MIN_TOKENS - 1), "below the crossover"),
    (dict(head_dim=64), "the clip decoder's head width"),
    (dict(dtype=torch.float32), "not a dtype the fused backends read"),
    (dict(device=CPU), "no kernel off CUDA"),
    (dict(sample_sigmas=None), "no schedule to place the window on"),
    (dict(sigma=float(window_sigmas(SCHEDULE)[0]) + 0.05), "before the window"),
    (dict(sigma=float(window_sigmas(SCHEDULE)[1]) - 0.05), "after the window"),
])
def test_what_keeps_a_step_dense(kernel_present, change, why):
    assert _plan(**change) is None, why


def test_a_layout_that_does_not_describe_the_call_keeps_it_dense(kernel_present):
    """Refusing beats running sparse with no idea where the conditioning is."""
    lay = _lay()
    assert _plan(layout=lay, tokens=lay.seq_len) is not None
    assert _plan(layout=lay, tokens=lay.seq_len - 1) is None


def test_no_compiled_kernel_means_dense(monkeypatch):
    monkeypatch.setattr(sol, "available", kernels_at())
    assert _plan() is None


def test_a_head_width_the_device_has_no_kernel_for_means_dense(monkeypatch):
    """The kernel is built per head width, so which widths route is its answer and not ours."""
    monkeypatch.setattr(sol, "available", kernels_at(HEAD_WIDTH))
    assert _plan() is not None
    assert _plan(head_dim=HEAD_WIDTH * 2) is None


def test_a_run_that_permits_no_routing_stays_dense(kernel_present):
    assert _plan() is not None
    set_run(())
    assert _plan() is None


def test_the_crossover_holds_whatever_the_permission(kernel_present):
    """The floors decide for every run that asks: no permission walks past them."""
    tiny = _lay(text_len=1, latent_t=1, latent_h=2, latent_w=2, audio_t=0, keyframes=[])
    assert tiny.seq_len < sol.MIN_TOKENS
    assert _plan(layout=tiny) is None


def test_an_order_and_an_augmentation_are_alternatives(kernel_present):
    """The kernel takes the pooled tail per row once blocks hold similar keys and refuses the
    pair, so the refusal belongs here too: a recipe that asks for both is a decision that has
    to be made, not a combination that quietly loses one of its halves.
    """
    with pytest.raises(ValueError, match="alternatives"):
        route(tokens=MIN_TOKENS, sigma=0.5, sinks=(0, 1), device=CUDA,
              dtype=torch.bfloat16, head_dim=HEAD_WIDTH, tau=TAU,
              order_refresh=1, key_order_from=BLOCK, token_aug=64)


def test_a_grouping_row_must_be_a_whole_block(kernel_present):
    """Sinks and grouping are counted in blocks, so a row in the middle of one would make both
    sides disagree about where a block starts."""
    with pytest.raises(ValueError, match="multiple of"):
        route(tokens=MIN_TOKENS, sigma=0.5, sinks=(0, 1), device=CUDA,
              dtype=torch.bfloat16, head_dim=HEAD_WIDTH, tau=TAU,
              order_refresh=1, key_order_from=BLOCK + 1)


# ---------------------------------------------------------------- the plumbing


HIDDEN, HEADS, HEAD_DIM_TINY, TOKENS = 32, 2, 8, 12
ROT = 3   # a rope narrower than the head, so the idle tail is part of the check


def _attention() -> trunk.Attention:
    torch.manual_seed(3)
    return trunk.Attention(HIDDEN, HEADS, HEAD_DIM_TINY, eps=1e-6).eval().requires_grad_(False)


def _rope():
    return (torch.randn(1, 1, TOKENS, ROT), torch.randn(1, 1, TOKENS, ROT))


class Backend:
    """Stands in for an attention backend, keeping what it was handed.

    Both answer token-major, which is what the block's output projection reads: SDPA
    returns ``[B, L, H*D]``, the kernel ``[B, T, H, D]``.
    """

    def __init__(self, token_major: bool):
        self.args = None
        self.token_major = token_major

    def __call__(self, q, k, v, *rest):
        self.args = (q, k, v) + tuple(rest)
        if self.token_major:
            return torch.zeros_like(q)
        return torch.zeros(q.shape[0], q.shape[2], q.shape[1] * q.shape[3])


def test_dense_hands_the_backend_head_major_operands(monkeypatch):
    backend = Backend(token_major=False)
    monkeypatch.setattr(trunk, "attend", backend)
    out = _attention()(torch.randn(1, TOKENS, HIDDEN), _rope())
    q, k, v = backend.args[:3]
    assert q.shape == (1, HEADS, TOKENS, HEAD_DIM_TINY)
    assert out.shape == (1, TOKENS, HIDDEN)


def test_the_sparse_branch_reaches_the_kernel_token_major(monkeypatch):
    backend = Backend(token_major=True)
    monkeypatch.setattr(trunk, "sol_attention", backend)
    plan = SolAttention(TAU, TOKEN_AUG_MAX, (0, 1), (0, 1))
    _attention()(torch.randn(1, TOKENS, HIDDEN), _rope(), None, plan)
    q, k, v, handed, cache = backend.args
    assert handed is plan
    assert isinstance(cache, sol.OrderCache)
    assert q.shape == (1, TOKENS, HEADS, HEAD_DIM_TINY)


def test_the_two_branches_rotate_the_same_queries(monkeypatch):
    """The kernel reads ``[B, T, H, D]``, so the rope table is turned to meet it.

    Same weights, same input: the only difference allowed between the branches is the
    order the operands are written in.
    """
    dense, sparsed = Backend(token_major=False), Backend(token_major=True)
    monkeypatch.setattr(trunk, "attend", dense)
    monkeypatch.setattr(trunk, "sol_attention", sparsed)
    x, rope = torch.randn(1, TOKENS, HIDDEN), _rope()
    _attention()(x, rope)
    _attention()(x, rope, None, SolAttention(TAU, TOKEN_AUG_MAX, (0, 1), (0, 1)))
    for i in (0, 1, 2):
        assert torch.equal(dense.args[i].transpose(1, 2), sparsed.args[i])


# ---------------------------------------------------------------- the trunks


def test_the_av_trunk_hands_the_steps_plan_to_every_block(monkeypatch):
    dit, lay = _av_dit(), _av_layout()
    plan = SolAttention(TAU, TOKEN_AUG_MAX, (0, 2), (1, 2))
    seen = []

    def kernel(q, k, v, handed, *rest):
        seen.append((q.shape[1], handed))
        return torch.zeros_like(q)

    monkeypatch.setattr(av, "sol_plan", lambda **kw: plan)
    monkeypatch.setattr(trunk, "sol_attention", kernel)
    _run(dit, lay)
    assert len(seen) == dit.params.num_layers
    assert {handed for _, handed in seen} == {plan}
    assert {tokens for tokens, _ in seen} == {lay.seq_len}


def test_a_dense_run_never_reaches_the_kernel(monkeypatch):
    """A CPU run, so the gate refuses and the branch inside the block is inert."""
    dit, lay = _av_dit(), _av_layout()
    reached = []
    monkeypatch.setattr(trunk, "sol_attention",
                        lambda q, k, v, plan, *rest: reached.append(q) or torch.zeros_like(q))
    out = _run(dit, lay)
    assert not reached
    assert torch.isfinite(out[0]).all() and torch.isfinite(out[1]).all()


# --------------------------------------------------------- the reused grouping


class Planner:
    """A stand-in for the backend's ``sol_key_order``: counts plans, hands back one
    distinguishable grouping per call. The cache never reads the order, so a string
    will do -- what is under test is who asks the planner and when.
    """

    def __init__(self):
        self.calls = 0

    def __call__(self, q, k, start):
        self.calls += 1
        return f"grouping-{self.calls}"


def _grouped(sigma: float, refresh: int) -> SolAttention:
    return SolAttention(TAU, topk_ratio=TOPK, key_order_from=BLOCK,
                        sigma=sigma, order_refresh=refresh)


def test_a_plan_carries_the_identity_the_cache_keys_on(kernel_present):
    """The grouping outlives the step that planned it, so the plan has to say which step
    it was: a flow sigma descends, and one that fails to is a new run.
    """
    plan = _plan()
    assert plan.sigma == pytest.approx(float(SCHEDULE[5]))
    assert plan.order_refresh == ORDER_REFRESH


def test_a_still_run_asks_its_plan_for_no_grouping_reuse(monkeypatch):
    """Cross-step reuse of a grouping was measured on still captures and died there, so
    the still trunk's call -- not just the constant -- must say replan-every-call.
    """
    import thenoise.dit.h3.image as h3_image
    from test_dit_h3_image import _tiny_dit, _forward

    seen = {}
    monkeypatch.setattr(h3_image, "sol_plan", lambda **kw: seen.update(kw) or None)
    dit = _tiny_dit()
    _forward(dit, torch.randn(1, 4, 6, 6), 0.75,
             torch.randn(1, 5, dit.params.hidden_size), Layout.image(5, 6, 6),
             sample_sigmas=torch.tensor([1.0, 0.5, 0.0]))
    assert seen["window"] == STILL_WINDOW
    assert seen["order_refresh"] == STILL_ORDER_REFRESH == 1


def test_a_grouping_serves_exactly_refresh_steps():
    cache, planner = sol.OrderCache(), Planner()
    q = k = torch.zeros(1, 128, 2, 8)
    served = [cache.order_for(planner, q, k, _grouped(s, 3))
              for s in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4)]
    assert planner.calls == 2
    assert served[0] == served[1] == served[2]
    assert served[3] == served[4] == served[5] != served[0]


def test_refresh_1_is_the_replanning_the_public_api_does():
    cache, planner = sol.OrderCache(), Planner()
    q = k = torch.zeros(1, 128, 2, 8)
    for s in (0.9, 0.8, 0.7):
        cache.order_for(planner, q, k, _grouped(s, 1))
    assert planner.calls == 3


def test_an_ascending_sigma_drops_the_grouping():
    """A schedule that fails to descend is a new run, not a fast one: the previous video's
    tiles name none of this one's rows.
    """
    cache, planner = sol.OrderCache(), Planner()
    q = k = torch.zeros(1, 128, 2, 8)
    cache.order_for(planner, q, k, _grouped(0.9, 8))
    cache.order_for(planner, q, k, _grouped(0.8, 8))
    assert planner.calls == 1
    cache.order_for(planner, q, k, _grouped(0.95, 8))
    assert planner.calls == 2


def test_a_different_shape_drops_the_grouping():
    cache, planner = sol.OrderCache(), Planner()
    plan = _grouped(0.9, 8)
    cache.order_for(planner, torch.zeros(1, 128, 2, 8), torch.zeros(1, 128, 2, 8), plan)
    cache.order_for(planner, torch.zeros(1, 256, 2, 8), torch.zeros(1, 256, 2, 8), plan)
    assert planner.calls == 2


def test_a_plan_without_a_descending_sigma_never_reuses():
    """``SolAttention()`` defaults are the safe answer: without a step identity there is
    nothing to key on, so every call replans.
    """
    cache, planner = sol.OrderCache(), Planner()
    q = k = torch.zeros(1, 128, 2, 8)
    for _ in range(3):
        cache.order_for(planner, q, k, SolAttention(TAU, key_order_from=BLOCK))
    assert planner.calls == 3


def test_a_backend_that_takes_orders_gets_the_cached_grouping(monkeypatch):
    planned, kernelled = Planner(), []

    def kernel(q, k, v, **kwargs):
        kernelled.append(kwargs)
        return torch.zeros_like(q)

    monkeypatch.setattr(sol, "grouped_backend", lambda: (kernel, planned))
    public = []
    monkeypatch.setattr(sol, "sol_attn",
                        lambda q, k, v, **kw: public.append(kw) or torch.zeros_like(q))
    q = k = v = torch.zeros(1, 128, 2, 8)
    plan = _grouped(0.9, 2)
    cache = sol.OrderCache()
    sol.sol_attention(q, k, v, plan, cache)
    sol.sol_attention(q, k, v, _grouped(0.8, 2), cache)
    assert not public
    assert len(kernelled) == 2 and planned.calls == 1
    assert kernelled[0]["order"] is kernelled[1]["order"]
    assert "key_order_from" not in kernelled[0]


def test_without_the_order_seam_the_public_entry_point_plans(monkeypatch):
    monkeypatch.setattr(sol, "grouped_backend", lambda: None)
    public = []
    monkeypatch.setattr(sol, "sol_attn",
                        lambda q, k, v, **kw: public.append(kw) or torch.zeros_like(q))
    q = k = v = torch.zeros(1, 128, 2, 8)
    sol.sol_attention(q, k, v, _grouped(0.9, 2), sol.OrderCache())
    assert public[0]["key_order_from"] == BLOCK


def test_the_grouping_planner_closes_an_ambient_autocast():
    """Spark's grouping is estimated by eager matmuls, and a bf16 autocast — which
    image trunks run a whole denoise in — recasts its fp32 Gram to bf16 before eigh
    is asked to factor it. An order is an int32 permutation; autocast has no claim
    on the arithmetic that finds it.
    """
    seen = {}

    def planner(q, k, start):
        seen["inside"] = torch.is_autocast_enabled(q.device.type)
        return "order"

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        assert torch.is_autocast_enabled("cpu")
        assert sol.OrderCache().order_for(planner, torch.zeros(1, 128, 2, 8),
                                          torch.zeros(1, 128, 2, 8),
                                          _grouped(0.9, 1)) == "order"
    assert seen["inside"] is False


def test_operands_reach_the_kernel_in_the_projections_dtype(monkeypatch):
    """An autocast run's QK-norm answers fp32 — its op policy says so — and the
    kernel takes one dtype with no policy to reconcile: q/k come down to v's, the
    reconciliation the dense path gets from autocast at SDPA's op boundary.
    """
    monkeypatch.setattr(sol, "grouped_backend", lambda: None)
    handed = []
    monkeypatch.setattr(
        sol, "sol_attn", lambda q, k, v, **kw: handed.append(
            (q.dtype, k.dtype, v.dtype)) or torch.zeros_like(q))
    sol.sol_attention(torch.zeros(1, 128, 2, 8, dtype=torch.float32),
                      torch.zeros(1, 128, 2, 8, dtype=torch.float32),
                      torch.zeros(1, 128, 2, 8, dtype=torch.bfloat16),
                      _grouped(0.9, 1))
    assert handed[0] == (torch.bfloat16,) * 3
