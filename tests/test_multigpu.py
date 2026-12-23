"""``thenoise.multigpu``: parsing, refusals, unit discovery, assignment, wrapping and pinning
(no GPU).

The wrapping tests run on cpu alone: a split over one device must leave results unchanged,
and the per-forward cache must hand the same copy to every unit that asks.
"""
from __future__ import annotations

import dataclasses
import inspect
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from thenoise import multigpu
from conftest import resolves_to
import thenoise.models as model_catalog
from thenoise.memory import MemoryManager
from thenoise.runtime import ModelPaths, Runtime, Settings


class _Block(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.lin = nn.Linear(dim, dim)

    def forward(self, x, temb=None):
        return self.lin(x) + (temb if temb is not None else 0)


class _ToyDiT(nn.Module):
    def __init__(self, n=6, dim=8):
        super().__init__()
        self.embed = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList(_Block(dim) for _ in range(n))
        self.inner = nn.Module()
        self.inner.more = nn.ModuleList(_Block(dim) for _ in range(2))
        self.final = nn.Linear(dim, dim)
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        temb = torch.ones_like(x)
        x = self.embed(x)
        for b in self.blocks:
            x = b(x, temb=temb)
        for b in self.inner.more:
            x = b(x)
        return self.final(x) * self.scale


CPU = torch.device("cpu")
D0, D1, D2 = (torch.device("cuda", i) for i in range(3))
_STAGE = multigpu.reserve_bytes(multigpu._STAGE_PIXELS)     # what the primary keeps free


def test_parse_devices(monkeypatch):
    assert multigpu.parse_devices("").devices == []
    assert multigpu.parse_devices("cuda:0, cuda:1").devices == [D0, D1]
    with pytest.raises(ValueError):
        multigpu.parse_devices("cuda:0,cuda:0")
    # a bare "cuda" is the current device, not always index 0
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert multigpu.parse_devices("cuda,cuda:0").devices == [D1, D0]


def _gpus(monkeypatch, free, integrated=()):
    """``free`` GiB per visible GPU; ``integrated`` indices share the host's memory."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: bool(free))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(free))
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda dev: SimpleNamespace(is_integrated=dev.index in integrated))
    monkeypatch.setattr(multigpu, "get_available_memory", lambda dev: free[dev.index] * (1 << 30))


@pytest.mark.parametrize("free, integrated, order", [
    ((8, 16, 12), (), [D1, D2, D0]),            # the roomiest is the primary
    ((12, 12), (), [D0, D1]),                   # a tie keeps the index order
    ((96, 16, 12), (0,), [D1, D2]),             # an integrated GPU stays out
    ((96,), (0,), [D0]),                        # unless it is all there is
    ((), (), []),                               # no GPU: as without the flag
])
def test_auto_takes_every_card_the_roomiest_first(monkeypatch, free, integrated, order):
    _gpus(monkeypatch, free, integrated)
    spec = multigpu.parse_devices(" auto ")
    assert spec.devices == order and spec.auto and not spec.caps


@pytest.mark.parametrize("flag", ["auto,cuda:1", "auto@6"])
def test_auto_stands_alone(flag):
    with pytest.raises(ValueError, match="bad device 'auto'"):
        multigpu.parse_devices(flag)


def test_device_caps_belong_to_their_spec():
    spec = multigpu.parse_devices("cuda:0@1.5,cuda:1")
    assert spec.devices == [D0, D1]
    assert spec.caps == {D0: int(1.5 * (1 << 30))}
    assert multigpu.parse_devices("cuda:0,cuda:1").caps == {}      # nothing carried over


def test_a_cap_limits_a_budget(monkeypatch):
    monkeypatch.setattr(multigpu, "get_available_memory", lambda device: 100 << 30)
    caps = {D0: 6 << 30}
    budgets = multigpu._budgets(nn.Linear(2, 2), [D0, D1], caps)
    assert budgets[0] == 6 << 30 and budgets[1] > 6 << 30


def test_parse_placement():
    assert multigpu.parse_placement("dit=split, text-encoder=cuda:1") == {
        "dit": "split", "text_encoder": "cuda:1"}
    with pytest.raises(ValueError):
        multigpu.parse_placement("dit")


@pytest.mark.parametrize("devices, place, message", [
    ("", "dit=split", "--place needs --devices"),
    ("", "dit", "bad --place entry"),                       # malformed is refused, not skipped
    ("cuda:0,cuda:1", "text_encoder=cuda:2", "not in --devices"),
    ("cuda:0,cpu", "", "wrong image"),
    ("cuda:0", "dit=split", "two or more"),
    ("cuda:0,cuda:0", "", "twice"),
])
def test_bad_stacking_is_refused_before_anything_loads(devices, place, message):
    with pytest.raises(ValueError, match=message):
        Runtime(Settings(devices=devices, placement=place))


def test_a_dit_on_cpu_is_refused_before_it_loads(monkeypatch, fake_model_cls):
    constructed: list = []
    from thenoise.models.base import DiffusionModel
    cls = fake_model_cls(constructed=constructed, REQUIRED_COMPONENTS=(),
                         dit_roles=classmethod(DiffusionModel.dit_roles.__func__))
    monkeypatch.setattr(model_catalog, "resolve", resolves_to(cls))
    from thenoise.models.config import ModelConfig
    monkeypatch.setattr(ModelConfig, "all_headers", lambda self: {role: None for role in self.paths})
    runtime = Runtime(Settings(devices="cuda:0,cuda:1", placement="dit=cpu"))
    with pytest.raises(ValueError, match="dit=cpu"):
        runtime.load(ModelPaths("dit"))
    assert constructed == []
    low = Runtime(Settings(devices="cuda:0,cuda:1", placement="dit_low=cpu"))
    with pytest.raises(ValueError, match="dit_low=cpu"):
        low.load(ModelPaths("dit", dit_low_path="low"))


def test_a_text_encoder_may_go_to_cpu():
    spec = multigpu.parse_stack("cuda:0,cuda:1", "text-encoder=cpu,vae=cuda:1")
    assert spec.placement == {"text_encoder": "cpu", "vae": "cuda:1"}
    multigpu.check_dit_placement(spec, ["dit"])


def test_default_placement():
    plan = multigpu.default_placement(["dit", "dit_low"], ["dit", "dit_low", "text_encoder", "vae"],
                                      [D0, D1])
    assert plan == {"dit": "split", "dit_low": "split", "text_encoder": "cuda:1"}
    assert multigpu.default_placement(["dit"], ["dit"], [D0]) == {}


def test_without_devices_nothing_is_touched(monkeypatch, fake_model_cls):
    """The contract for everyone not using --devices: no hooks, no spreads, same device."""
    class Model:
        def __init__(self, **_):
            self.memory = MemoryManager("cpu", "cpu")
            self.dit, self.vae = _ToyDiT(), _Vae()
            self.memory.register("dit", self.dit)
            self.memory.register("vae", self.vae)

    cls = fake_model_cls(REQUIRED_COMPONENTS=(), __init__=lambda self, **kw: Model.__init__(self))
    monkeypatch.setattr(model_catalog, "resolve", resolves_to(cls))
    settings = Settings(device="cpu", offload_device="cpu")
    runtime = Runtime(settings)
    runtime.load(ModelPaths("dit"))
    model = runtime.model
    assert runtime._spreads == {} and settings.device == "cpu" and runtime.device == "cpu"
    for module in (*model.dit.modules(), *model.vae.modules()):
        assert not module._forward_hooks and not module._forward_pre_hooks
        assert "forward" not in module.__dict__
    assert not model.memory._pinned


def test_split_units_opens_module_lists_in_order():
    names = [(n, b) for n, _u, b in multigpu.split_units(_ToyDiT())]
    assert names == [("embed", False)] + [(f"blocks.{i}", True) for i in range(6)] + [
        ("inner.more.0", True), ("inner.more.1", True), ("final", False)]


def _blocks(units, where):
    return [w for (_, _, b), w in zip(units, where) if b]


def test_assign_fills_in_order_and_keeps_glue_on_primary():
    units = multigpu.split_units(_ToyDiT())
    block = multigpu.weight_bytes(units[1][1])
    glue = sum(multigpu.weight_bytes(u) for _, u, b in units if not b)
    # the primary's glue comes out of its budget: shares of 2, 3 and 3 of the 8 blocks
    where = multigpu.assign(units, [D0, D1, D2], [2 * block + glue, 3 * block, 3 * block])
    assert _blocks(units, where) == [D0, D0, D1, D1, D1, D2, D2, D2]
    # plenty of room everywhere: still spread, not all on the first device; the primary
    # also holds the glue, so equal room leaves it fewer blocks
    where = multigpu.assign(units, [D0, D1], [100 * block, 100 * block])
    assert _blocks(units, where).count(D0) == 3 and _blocks(units, where).count(D1) == 5
    assert where[0] == D0 and where[-1] == D0             # embed and final on primary


def test_assign_budgets_what_it_places(caplog):
    units = multigpu.split_units(_ToyDiT())
    block = multigpu.weight_bytes(units[1][1])
    glue = sum(multigpu.weight_bytes(u) for _, u, b in units if not b)
    with caplog.at_level("WARNING"):
        where = multigpu.assign(units, [D0, D1], [block, block])
    assert _blocks(units, where).count(D1) >= 6           # the last device takes the rest
    assert "may run out" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING"):                      # blocks fit; only the glue tips it over
        multigpu.assign(units, [D0, D1], [4 * block + glue, 4 * block])
    assert caplog.text == ""


def test_spread_on_one_device_keeps_results_and_shares_copies():
    torch.manual_seed(0)
    model = _ToyDiT().eval()
    x = torch.randn(3, 8)
    with torch.no_grad():
        want = model(x)
    sp = multigpu.spread(model, [CPU])
    try:
        with torch.no_grad():
            got = model(x)
        torch.testing.assert_close(got, want)
        assert "forward" in model.blocks[0].__dict__
    finally:
        sp.remove()
    assert "forward" not in model.__dict__ and "forward" not in model.blocks[0].__dict__


def test_shared_cache_copies_once():
    cache = multigpu._Shared()
    t = torch.ones(4)
    dev = torch.device("meta")
    a = multigpu._to({"x": t, "y": [t]}, dev, cache)
    assert a["x"] is a["y"][0]                     # one copy, reused
    assert len(cache.copies) == 1
    u = torch.ones(4)                              # another tensor: never the cached copy
    b = multigpu._to(u, dev, cache)
    assert b is not a["x"] and len(cache.copies) == 2


def test_a_mapping_is_copied_not_edited():
    class Out(dict):
        def __init__(self, a=None):                # cannot be rebuilt from its items
            super().__init__(a=a)

    src = Out(a=torch.ones(2))
    moved = multigpu._to(src, torch.device("meta"), None)
    assert moved is not src and moved["a"].device.type == "meta"
    assert src["a"].device.type == "cpu"


def test_memory_manager_pin_blocks_moves():
    mm = MemoryManager("cpu", "meta")
    comp = nn.Linear(4, 4)
    mm.register("dit", comp)
    weight = mm.weight_bytes("dit")
    mm.pin("dit")
    assert mm.weight_bytes("dit") == weight        # still reports what it occupies
    mm.offload("dit")
    assert comp.weight.device.type == "cpu"        # pinned: offload left it alone
    with pytest.raises(KeyError):
        mm.pin("nope")


def test_apply_pins_what_it_moves():
    class Model:
        memory = MemoryManager("cpu", "meta")

    model = Model()
    model.memory.register("dit", _ToyDiT())
    model.memory.register("vae", _Vae())
    # primary cpu, the second "card" meta: a real two-device apply without a GPU
    done = multigpu.apply(model, multigpu.DeviceSpec(devices=[CPU, torch.device("meta")]),
                          {"dit": "split", "vae": "cpu"})
    assert set(done) == {"dit"}                    # vae is already on the primary
    assert model.memory._pinned == {"dit"}



class _Vae(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(4, 4)
        self.dec = nn.Linear(4, 4)

    def forward(self, x):
        return self.dec(self.enc(x))

    def decode(self, z):
        return self.dec(z)

    def decode_frames(self, z):
        for _ in range(3):
            yield self.dec(z)


def test_place_wraps_public_methods_and_undoes():
    vae = _Vae().eval()
    x = torch.randn(2, 4)
    with torch.no_grad():
        want_f, want_d = vae(x), vae.decode(x)
    sp = multigpu.place(vae, CPU, CPU)
    with torch.no_grad():
        torch.testing.assert_close(vae(x), want_f)
        torch.testing.assert_close(vae.decode(x), want_d)
    assert "decode" in vae.__dict__ and not vae.enc.__dict__.get("forward")   # no child hooks
    assert vae.dec._forward_hooks == {} and vae.dec._forward_pre_hooks == {}
    sp.remove()
    assert "decode" not in vae.__dict__ and "forward" not in vae.__dict__


def test_place_keeps_a_generator_entry_point_lazy_and_clears_per_item():
    vae = _Vae().eval()
    x = torch.randn(2, 4)
    with torch.no_grad():
        want = list(vae.decode_frames(x))
    multigpu.place(vae, CPU, CPU)
    with torch.no_grad():
        out = vae.decode_frames(x)
        assert inspect.isgenerator(out)
        got = list(out)
    assert len(got) == 3
    for g in got:
        torch.testing.assert_close(g, want[0])


def test_a_generator_steps_on_its_device_and_clears_the_cache_per_item(monkeypatch):
    depth = []

    class Current:
        def __init__(self, device):
            pass

        def __enter__(self):
            depth.append(1)

        def __exit__(self, *exc):
            depth.pop()

    monkeypatch.setattr(torch.cuda, "device", Current)
    cache = multigpu._Shared()
    seen = []

    def frames():
        for i in range(3):
            seen.append(len(depth))                # current while the body runs
            cache.copies[(i, D1)] = (None, None)   # stands in for a copy made this step
            yield i

    out = multigpu._entry(frames, D1, None, clear=cache)()
    assert inspect.isgenerator(out) and seen == []
    for item in out:
        assert depth == [] and cache.copies == {}   # not current between items; cleared
    assert seen == [1, 1, 1]


def test_the_current_device_is_restored_when_a_unit_raises(monkeypatch):
    current = [0]

    class Current:
        def __init__(self, device):
            self.device = device.index

        def __enter__(self):
            self.prev, current[0] = current[0], self.device

        def __exit__(self, *exc):
            current[0] = self.prev

    monkeypatch.setattr(torch.cuda, "device", Current)

    def boom():
        assert current[0] == 1
        raise torch.cuda.OutOfMemoryError("retried by the memory manager")

    with pytest.raises(torch.cuda.OutOfMemoryError):
        multigpu._entry(boom, D1, D0)()
    assert current[0] == 0
    multigpu._entry(lambda: None, D1, D0)()          # and the retry starts from there
    assert current[0] == 0


_REQUIRED = ["--dit", "d", "--vae", "v", "--text-encoder", "t", "--prompt", "p"]


@pytest.mark.parametrize("command, takes", [
    (["serve"], True), (["generate", *_REQUIRED], True),
    (["edit", *_REQUIRED, "--image", "i"], True), (["video", *_REQUIRED], True),
    (["mesh", "--dit", "d", "--image", "i"], True),
    (["upscale", "--pixel-upscaler", "u", "--input", "i"], False), (["controlmap"], False),
])
def test_only_commands_that_stack_take_the_flags(command, takes):
    from thenoise.cli import build_parser
    args = build_parser().parse_args(command)
    assert (hasattr(args, "devices") and hasattr(args, "place")) == takes


class _NestedVae(nn.Module):
    """Public methods that call each other, as real VAEs do (decode -> normalize)."""
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)

    def normalize(self, z):
        return z * 2

    def decode(self, z):
        return self.lin(self.normalize(z))

    def frames(self, z):
        for i in range(2):
            yield self.decode(z + i)


def _count_moves(monkeypatch):
    calls = []
    real = multigpu._to

    def counting(obj, device, cache):
        calls.append(device)
        return real(obj, device, cache)

    monkeypatch.setattr(multigpu, "_to", counting)
    return calls


def test_place_nested_entry_points_move_once(monkeypatch):
    vae = _NestedVae().eval()
    cpu = torch.device("cpu")
    sp = multigpu.place(vae, cpu, cpu)
    calls = _count_moves(monkeypatch)
    with torch.no_grad():
        vae.decode(torch.randn(2, 4))
    assert len(calls) == 4          # args (+ its tensor) and kwargs in, result home: outer call only
    calls.clear()
    with torch.no_grad():
        out = list(vae.frames(torch.randn(2, 4)))
    assert len(out) == 2 and len(calls) == 3 + 2   # in once, each item home once
    sp.remove()


@pytest.mark.parametrize("placement", ["text_encoderr=cuda:1", "dit_missing=split"])
def test_unknown_placement_is_refused_before_loading(monkeypatch, fake_model_cls, placement):
    from thenoise.models.base import DiffusionModel
    from thenoise.models.config import ModelConfig
    constructed = []
    cls = fake_model_cls(constructed=constructed, REQUIRED_COMPONENTS=(),
                         dit_roles=classmethod(DiffusionModel.dit_roles.__func__))
    monkeypatch.setattr(model_catalog, "resolve", resolves_to(cls))
    monkeypatch.setattr(ModelConfig, "all_headers", lambda self: {role: None for role in self.paths})
    runtime = Runtime(Settings(devices="cuda:0,cuda:1", placement=placement))
    with pytest.raises(ValueError, match="--place: model has no component"):
        runtime.load(ModelPaths("dit"))
    assert constructed == []


@pytest.mark.parametrize("placement, demoted", [("", True), ("dit=cuda:1", False)])
def test_split_dit_stops_shipping_the_kv_cache_without_changing_other_instances(
        monkeypatch, placement, demoted):
    from conftest import StubModel
    from thenoise.utils.optimizations import (
        DEFAULT_OPTIMIZATIONS,
        KVCACHE,
        set_run,
    )

    class Cached(StubModel):
        """A stub that ships the reference KV cache among its optimizations."""

        DEFAULT_PREFS = {**StubModel.DEFAULT_PREFS,
                         "optimizations": (*DEFAULT_OPTIMIZATIONS, KVCACHE)}

    model = Cached()
    model.memory.register("dit", _ToyDiT())
    monkeypatch.setattr(multigpu, "apply", lambda *args: {})
    monkeypatch.setattr(multigpu, "device_room", lambda *args: None)     # no driver here
    runtime = Runtime(Settings(devices="cuda:0,cuda:1", placement=placement))
    runtime._stack(model, ["dit"])
    assert (KVCACHE in model.default_prefs["optimizations"]) is not demoted
    assert (KVCACHE in model.optimizations_supported()) is not demoted
    # The demotion is this instance's alone...
    assert KVCACHE in Cached().default_prefs["optimizations"]
    # ... a run that asks for it by name is refused, as any unshipped name is...
    if demoted:
        with pytest.raises(ValueError, match="does not ship 'kv_cache'"):
            model.resolve_optimizations([KVCACHE])
    # ... and even a directly-permitted cache stays unstarted: split blocks cannot
    # share one run-long buffer.
    set_run((KVCACHE,))
    model.start_kv_caches(cacheable=True, has_uncond=False)
    assert (model._kv_caches is not None) is not demoted


def test_unknown_headroom_uses_weight_share_and_respects_caps(monkeypatch):
    monkeypatch.setattr(multigpu, "get_available_memory", lambda device: None)
    model = _ToyDiT()
    size = multigpu.weight_bytes(model)
    assert multigpu._budgets(model, [D0, D1], {D0: size // 2}) == [size // 2, size]


def test_level_leaves_every_device_the_same_room():
    shares = multigpu._level([10, 6, 4], 8)
    assert sum(shares) == pytest.approx(8)
    rooms = [b - s for b, s in zip([10, 6, 4], shares) if s > 0]
    assert max(rooms) - min(rooms) < 1e-6                  # equal room where it takes any
    assert multigpu._level([3, 3], 9) == [3, 3]            # over budget: everything fills


def test_assign_with_unequal_room_gives_the_big_device_more():
    units = multigpu.split_units(_ToyDiT())
    block = multigpu.weight_bytes(units[1][1])
    glue = sum(multigpu.weight_bytes(u) for _, u, b in units if not b)
    # 8 blocks over room of 10 and 4: equal room puts 7 on the first, proportion would put 6
    where = multigpu.assign(units, [D0, D1], [10 * block + glue, 4 * block])
    assert _blocks(units, where).count(D0) == 7


def test_a_dataclass_input_follows_the_unit():
    from dataclasses import dataclass as dc

    @dc(frozen=True)
    class Plan:
        mode: str
        mask: torch.Tensor

    plan = Plan("fill", torch.ones(2))
    meta = torch.device("meta")
    moved = multigpu._to(plan, meta, None)
    assert moved.mask.device == meta and moved.mode == "fill"
    assert plan.mask.device == CPU                         # rebuilt, not edited
    assert multigpu._to(plan, CPU, None) is plan            # nothing to move: same object


def test_a_moved_dataclass_keeps_what_replace_would_lose():
    @dataclasses.dataclass
    class Plan:
        mask: torch.Tensor
        n: dataclasses.InitVar[int] = 0
        seen: int = dataclasses.field(init=False, default=0)

        def __post_init__(self, n):
            if self.mask.device != CPU:
                raise ValueError("built off cpu")
            self.seen = n

    plan = Plan(torch.ones(2), n=3)
    plan.seen = 7                                          # set after construction
    moved = multigpu._to(plan, torch.device("meta"), None)
    assert moved is not plan and moved.mask.device.type == "meta"
    assert moved.seen == 7 and plan.mask.device == CPU     # kept; __post_init__ not re-run


def test_what_is_already_there_is_not_rebuilt():
    from dataclasses import dataclass as dc

    @dc
    class Plan:
        masks: tuple
        names: list

    t = torch.ones(2)
    plan = Plan((t, t), ["a"])
    assert multigpu._to(plan, CPU, None) is plan
    args = (t, [t], {"k": t})
    assert multigpu._to(args, CPU, None) is args


def test_text_encoder_goes_where_it_leaves_the_most_room():
    gib = 1 << 30
    names = ["dit", "text_encoder", "vae"]
    sizes = {"dit": 7 * gib, "text_encoder": 9 * gib, "vae": 1 * gib}
    room = {D0: 11 * gib, D1: 7 * gib, D2: 15 * gib}
    plan = multigpu.default_placement(["dit"], names, [D0, D1, D2], sizes, room)
    assert plan == {"dit": "split", "text_encoder": "cuda:2"}
    small = {D0: 8 * gib, D1: 8 * gib}                     # holds it, but not beside the DiT
    assert multigpu.default_placement(["dit"], names, [D0, D1], sizes, small)["text_encoder"] == "cpu"
    # no figures: the last device, as before
    assert multigpu.default_placement(["dit"], names, [D0, D1])["text_encoder"] == "cuda:1"


def test_requests_run_with_the_primary_current(monkeypatch):
    current = [0]

    class Current:
        def __init__(self, device):
            self.device = device.index

        def __enter__(self):
            self.prev, current[0] = current[0], self.device

        def __exit__(self, *exc):
            current[0] = self.prev

    monkeypatch.setattr(torch.cuda, "device", Current)
    runtime = Runtime(Settings(devices="cuda:2,cuda:0"))
    runtime._pipeline = object()
    assert runtime.run(lambda pipeline: current[0]) == 2
    assert current[0] == 0


def test_the_fit_check_keeps_the_reserve_of_every_split_device():
    gib = 1 << 30
    names = ["dit", "text_encoder", "vae"]
    sizes = {"dit": 35 * gib, "text_encoder": 6 * gib, "vae": 1 * gib}
    four = [torch.device("cuda", i) for i in range(4)]
    room = {d: 12 * gib for d in four}
    # 4 x (12 - 2) less the VAE and the stages leaves 31 GiB beside the encoder: not 35
    assert multigpu.default_placement(["dit"], names, four, sizes, room)["text_encoder"] == "cpu"
    sizes["dit"] = 30 * gib       # fits beside it on the primary: it stays managed there
    assert multigpu.default_placement(["dit"], names, four, sizes, room)["text_encoder"] == "cuda:0"
    sizes["text_encoder"] = 9 * gib   # 8 GiB left on the primary: pinned on another card
    sizes["dit"] = 20 * gib
    assert multigpu.default_placement(["dit"], names, four, sizes, room)["text_encoder"] == "cuda:1"


def test_an_explicit_placement_counts_on_its_own_device():
    gib = 1 << 30
    names = ["dit", "text_encoder", "vae"]
    sizes = {"dit": 3 * gib, "text_encoder": 9 * gib, "vae": 8 * gib}
    room = {D0: 12 * gib, D1: 16 * gib, D2: 12 * gib}
    plan = multigpu.default_placement(["dit"], names, [D0, D1, D2], sizes, room,
                                      placed={"vae": "cuda:1"})
    assert plan["text_encoder"] == "cuda:0"        # 9 GiB left on the primary holds it
    room[D0] = 10 * gib                            # 7 GiB left there: not the primary
    plan = multigpu.default_placement(["dit"], names, [D0, D1, D2], sizes, room,
                                      placed={"vae": "cuda:1"})
    assert plan["text_encoder"] == "cuda:2"        # cuda:1 already holds the 8 GiB VAE
    placed = {"text_encoder": "cpu"}               # the user's choice is not second-guessed
    assert multigpu.default_placement(["dit"], names, [D0, D1, D2], sizes, room,
                                      placed=placed) == {"dit": "split"}


def test_a_split_leaves_room_for_a_component_not_yet_on_the_primary(monkeypatch):
    gib = 1 << 30
    monkeypatch.setattr(multigpu, "get_available_memory", lambda device: 10 * gib)
    budgets = multigpu._budgets(nn.Linear(2, 2), [D0, D1], {}, hold={D0: 3 * gib})
    assert budgets == [5 * gib, 8 * gib]

    class Model:
        memory = MemoryManager("cpu", "meta")

    model, seen = Model(), {}
    encoder = nn.Linear(64, 64)                    # planned for the primary, still on cpu
    model.memory.register("dit", _ToyDiT())
    model.memory.register("text_encoder", encoder)

    def spread(module, devices, caps=None, hold=None, reserve=None):
        seen.update(hold=hold, reserve=reserve)
        return multigpu.Spread([])

    monkeypatch.setattr(multigpu, "spread", spread)
    multigpu.apply(model, multigpu.DeviceSpec(devices=[D0, D1]),
                   {"dit": "split", "text_encoder": "cuda:0"})
    assert seen == {"hold": {D0: multigpu.weight_bytes(encoder)}, "reserve": {D0: _STAGE}}


def test_the_split_keeps_the_stage_room_the_encoder_choice_assumed(monkeypatch):
    class Model:
        memory = MemoryManager("cpu", "meta")

    model, seen = Model(), {}
    model.memory.register("dit", _ToyDiT())

    def spread(module, devices, caps=None, hold=None, reserve=None):
        seen.update(hold=hold, reserve=reserve)
        return multigpu.Spread([])

    monkeypatch.setattr(multigpu, "spread", spread)
    multigpu.apply(model, multigpu.DeviceSpec(devices=[D0, D1]), {"dit": "split"})
    # nothing pending: the primary still keeps a stage's reserve, and only the primary does
    assert seen == {"hold": None, "reserve": {D0: _STAGE}}


def test_level_counts_the_room_after_a_passing_component_but_caps_by_it():
    gib = 1 << 30
    # 13 GiB of room on each card at denoise time; the primary must also fit a 9 GiB
    # encoder beside its share while encoding, so it may take at most 4 GiB.
    out = multigpu._level([13 * gib, 13 * gib], 7 * gib, limits=[4 * gib, 13 * gib])
    assert abs(out[0] - 3.5 * gib) < 1e6 and abs(out[1] - 3.5 * gib) < 1e6   # level: cap not hit
    out = multigpu._level([13 * gib, 13 * gib], 10 * gib, limits=[4 * gib, 13 * gib])
    assert abs(out[0] - 4 * gib) < 1e6 and abs(out[1] - 6 * gib) < 1e6       # cap hit: the rest moves
    # without the change the 9 GiB counted as taken: almost everything left the primary
    old = multigpu._level([4 * gib, 13 * gib], 7 * gib)
    assert old[0] < 0.1 * gib


def _sized(nbytes):
    """A module whose weights are ``nbytes`` of meta storage: sized, never allocated."""
    module = nn.Module()
    module.w = nn.Parameter(torch.empty(nbytes, dtype=torch.uint8, device="meta"), requires_grad=False)
    return module


@pytest.mark.parametrize("rooms, dit, encoder, caps, expected", [
    # GiB; a 1 GiB VAE sits on the primary
    ((12, 12, 12, 12), 30, 6, {}, "cuda:0"),     # fits beside the primary's share
    ((12, 12, 12, 12), 33, 6, {}, "cpu"),        # no card holds it beside the DiT
    ((12, 12, 12, 12), 35, 6, {}, "cpu"),
    ((16, 16), 12, 6, {}, "cuda:0"),
    ((16, 16), 12, 6, {1: 4}, "cuda:1"),         # cuda:1@4: the split may not use the rest
    ((16, 16), 18, 6, {}, "cuda:0"),
    ((16, 16), 18, 6, {1: 4}, "cpu"),            # ... and the DiT no longer fits beside it
])
def test_where_the_text_encoder_goes(rooms, dit, encoder, caps, expected):
    gib = 1 << 30
    devices = [torch.device("cuda", i) for i in range(len(rooms))]
    plan = multigpu.default_placement(
        ["dit"], ["dit", "text_encoder", "vae"], devices,
        sizes={"dit": dit * gib, "text_encoder": encoder * gib, "vae": 1 * gib},
        room={d: r * gib for d, r in zip(devices, rooms)},
        caps={devices[i]: cap * gib for i, cap in caps.items()})
    assert plan["text_encoder"] == expected


def test_an_encoder_still_on_cpu_is_held_back_from_the_split_on_the_primary(monkeypatch):
    gib = 1 << 30
    monkeypatch.setattr(multigpu, "get_available_memory", lambda device: 12 * gib)
    seen = {}
    real = multigpu.assign

    def assign(units, devices, budgets, limits=None):
        seen.update(budgets=list(budgets), limits=list(limits) if limits else None)
        return real(units, devices, budgets, limits)

    monkeypatch.setattr(multigpu, "assign", assign)
    # primary = cpu, the second card = meta: no GPU needed to run the split itself
    multigpu.spread(_ToyDiT(), [CPU, torch.device("meta")], hold={CPU: 9 * gib},
                    reserve={CPU: _STAGE})
    # the blocks may be split by the room left once the encoder is gone, but the primary's
    # share is capped by what it keeps free for the encoder's upload
    assert seen["budgets"][0] - seen["limits"][0] == 9 * gib
    assert seen["limits"][1] == seen["budgets"][1]


def test_stack_places_by_measured_room_and_counts_place(monkeypatch):
    gib = 1 << 30
    devs = [torch.device("cuda", i) for i in range(3)]
    free = dict(zip(devs, (12 * gib, 16 * gib, 12 * gib)))
    monkeypatch.setattr(multigpu, "get_available_memory", lambda d: free[d])

    class Model:
        memory = MemoryManager("cpu", "meta")
        CAPABILITIES: dict = {}
        DEFAULT_PREFS: dict = {"optimizations": ()}

    model = Model()
    for name, size in (("dit", 3), ("text_encoder", 9), ("vae", 8)):
        model.memory.register(name, _sized(size * gib))
    captured = {}
    monkeypatch.setattr(multigpu, "apply", lambda m, spec, plan: captured.update(plan=plan) or {})
    runtime = Runtime(Settings(devices="cuda:0,cuda:1,cuda:2", placement="vae=cuda:1"))
    runtime._stack(model, ["dit"])
    # the 8 GiB VAE sits on cuda:1; the primary has 12 - 2 (reserve) - the stage left
    assert captured["plan"] == {"dit": "split", "text_encoder": "cuda:0", "vae": "cuda:1"}
    # without --place the VAE stays on the primary and the encoder no longer fits there
    free[devs[0]] = 10 * gib
    runtime = Runtime(Settings(devices="cuda:0,cuda:1,cuda:2", placement="vae=cuda:1"))
    runtime._stack(model, ["dit"])
    assert captured["plan"]["text_encoder"] == "cuda:2"


@pytest.mark.parametrize("devices, place, over, split", [
    ("auto", "", 0, False),                     # exactly fills the card beside the stage reserve
    ("auto", "", 1, True),                      # one byte more: fits the card, not beside the reserve
    ("auto", "vae=cuda:0", 0, True),            # --place asks for a stack
    ("cuda:1,cuda:0", "", 0, True),             # named cards are always used
])
def test_auto_splits_only_what_one_card_cannot_hold(monkeypatch, devices, place, over, split):
    _gpus(monkeypatch, (12, 16))

    class Model:
        memory = MemoryManager("cpu", "meta")
        CAPABILITIES: dict = {}
        DEFAULT_PREFS: dict = {"optimizations": ("kv_cache",)}

    model = Model()
    dit = (16 << 30) - multigpu.reserve_bytes(multigpu._STAGE_PIXELS) + over
    for name, size in (("dit", dit), ("text_encoder", 4 << 30), ("vae", 1 << 30)):
        model.memory.register(name, _sized(size))
    plans = []
    monkeypatch.setattr(multigpu, "apply", lambda m, spec, plan: plans.append(plan) or {})
    runtime = Runtime(Settings(devices=devices, placement=place))
    runtime._stack(model, ["dit"])
    assert runtime.device == "cuda:1"
    assert [plan["dit"] for plan in plans] == (["split"] if split else [])
    # a model left whole keeps what a split has to give up
    assert model.DEFAULT_PREFS["optimizations"] == (() if split else ("kv_cache",))


def test_stack_hands_the_caps_to_the_encoder_choice(monkeypatch):
    seen = {}
    monkeypatch.setattr(multigpu, "default_placement",
                        lambda *args, **kwargs: seen.update(kwargs) or {"dit": "split"})
    monkeypatch.setattr(multigpu, "device_room", lambda *args: None)
    monkeypatch.setattr(multigpu, "apply", lambda model, spec, plan: {})

    class Model:
        memory = MemoryManager("cpu", "meta")
        CAPABILITIES: dict = {}
        DEFAULT_PREFS: dict = {"optimizations": ()}

    Runtime(Settings(devices="cuda:0,cuda:1@4"))._stack(Model(), ["dit"])
    assert seen["caps"] == {torch.device("cuda", 1): 4 << 30}


def _one_device_model(monkeypatch, fake_model_cls):
    class Model:
        def __init__(self, **_):
            self.memory = MemoryManager("cpu", "cpu")
            self.dit, self.vae = _ToyDiT(), _Vae()
            self.memory.register("dit", self.dit)
            self.memory.register("vae", self.vae)

    from thenoise.models.base import DiffusionModel
    from thenoise.models.config import ModelConfig
    cls = fake_model_cls(REQUIRED_COMPONENTS=(), __init__=lambda self, **kw: Model.__init__(self),
                         dit_roles=classmethod(DiffusionModel.dit_roles.__func__))
    monkeypatch.setattr(model_catalog, "resolve", resolves_to(cls))
    monkeypatch.setattr(ModelConfig, "all_headers", lambda self: {role: None for role in self.paths})
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())    # no CUDA here
    return cls


def _forbid_placement_and_measuring(monkeypatch, *, allow=()):
    def forbidden(*_a, **_k):
        raise AssertionError("single-device path reached placement or measurement code")

    for name in ("default_placement", "device_room", "spread", "place", "get_available_memory",
                 "_budgets", "assign", "split_units"):
        if name not in allow:
            monkeypatch.setattr(multigpu, name, forbidden)


@pytest.mark.parametrize("settings", [{}, {"devices": "cuda:0"}], ids=["no --devices", "one device"])
def test_one_device_without_place_is_a_strict_no_op(monkeypatch, fake_model_cls, settings):
    """Strix Halo: no --devices (or one) and no --place calls no placement or measurement
    code and moves nothing."""
    _forbid_placement_and_measuring(monkeypatch)
    cls = _one_device_model(monkeypatch, fake_model_cls)
    runtime = Runtime(Settings(**settings))
    runtime.load(ModelPaths("dit"))
    model = runtime.model
    assert runtime._spreads == {} and runtime.device == settings.get("devices", Settings().device)
    assert {p.device for m in (model.dit, model.vae) for p in m.parameters()} == {CPU}
    for module in (*model.dit.modules(), *model.vae.modules()):
        assert not module._forward_hooks and not module._forward_pre_hooks
        assert "forward" not in module.__dict__
    assert not model.memory._pinned
    assert model.CAPABILITIES == cls.CAPABILITIES


def test_one_device_takes_an_explicit_place_without_measuring(monkeypatch, fake_model_cls):
    """As on main: ``--devices cuda:0 --place vae=cpu`` is accepted and applied, and the
    plan is only what --place fixed: no default plan, no room, no split."""
    placed = []
    real = multigpu.place
    _forbid_placement_and_measuring(monkeypatch, allow=("place",))
    monkeypatch.setattr(multigpu, "place", lambda m, d, p: placed.append((m, d)) or real(m, d, p))
    _one_device_model(monkeypatch, fake_model_cls)
    runtime = Runtime(Settings(devices="cuda:0", placement="vae=cpu"))
    runtime.load(ModelPaths("dit"))
    model = runtime.model
    assert [d for _m, d in placed] == [CPU] and list(runtime._spreads) == ["vae"]
    assert {p.device for p in model.vae.parameters()} == {CPU}
    assert "forward" in model.vae.__dict__ and model.memory._pinned == {"vae"}
    assert "forward" not in model.dit.__dict__          # the DiT was not touched
    # apply() on its own: a whole move works, a split is never reached
    assert multigpu.apply(model, runtime._stack_spec, {}) == {}


def test_one_device_refuses_a_split_as_on_main():
    with pytest.raises(ValueError, match="two or more"):
        multigpu.parse_stack("cuda:0", "dit=split")
    with pytest.raises(ValueError, match="--place needs --devices"):
        multigpu.parse_stack("", "vae=cpu")
    assert multigpu.parse_stack("cuda:0", "vae=cpu").placement == {"vae": "cpu"}
