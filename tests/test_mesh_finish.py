"""The shape after it is cut: the declared finish chain, and what each filter does.

The assertions are made against spheres and detached tetrahedra cut by the real
extractor, so a filter that quietly opened the surface or ate the shape shows up here
rather than in a file somebody tries to print.
"""
import math
import subprocess
import sys
import types

import numpy as np
import pytest
import torch
from conftest import beside_the_shape, edge_multiplicity, sphere_cut, tetra
from test_mesh_controller import DEFAULTS, FakeShapeModel

from thenoise.mesh.extract import Mesh, extract_surface
from thenoise.mesh.finish import (CHAIN, FILTERS, FINISH_NAMES, MeshFinishOptions,
                                  finish, finish_apart, filter_specs, finish_mesh,
                                  flat_options)
from thenoise.mesh.finish import cleanup
from thenoise.mesh.finish.cleanup import drop_islands
from thenoise.mesh.finish.fill import fill_holes, open_rims
from thenoise.mesh.finish.simplify import reduce_to
from thenoise.mesh.finish.smooth import MAX_ROUNDS, relax_surface
from thenoise.mesh.octree import sample_sdf
from thenoise.mesh.spec import MeshSpec
from thenoise.postprocess.options import PostprocessOptions
from thenoise.utils.options import options_schema


def painted(mesh: Mesh) -> Mesh:
    """A colour per vertex, made of the vertex's own position: no filter can invent one."""
    low, high = mesh.vertices.amin(0), mesh.vertices.amax(0)
    return mesh.with_colors((mesh.vertices - low) / (high - low))


def pieces(mesh: Mesh) -> int:
    """Counted by hand, so the filter is not measured with its own algorithm."""
    parent = {}

    def find(v):
        while parent.setdefault(v, v) != v:
            v = parent[v]
        return v

    for face in mesh.faces.tolist():
        for a, b in zip(face, face[1:] + face[:1]):
            parent[find(a)] = find(b)
    return len({find(v) for v in parent})


def diagonal(mesh: Mesh) -> float:
    """The diagonal of the space a mesh occupies: what `floaters` measures pieces against."""
    return float((mesh.vertices.amax(dim=0) - mesh.vertices.amin(dim=0)).norm())


def area(mesh: Mesh) -> float:
    """In numpy rather than through ``Mesh``, so no filter is measured with its own arithmetic."""
    corners = mesh.vertices.numpy()[mesh.faces.numpy()]
    return float(np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0],
                                         corners[:, 2] - corners[:, 0]), axis=1).sum()
                 / 2.0)


class _NothingAsked:
    """What the chain gets when the request left every knob alone."""

    def __init__(self):
        self.stages = []

    def check(self) -> None:
        pass

    def progress(self, stage, *rest) -> None:
        self.stages.append(stage)


# -------------------------------------------------------------- the declaration


def test_the_chain_runs_in_the_order_it_is_declared():
    assert [spec.name for spec in CHAIN] == ["floaters", "holes", "simplify", "smooth"]
    assert [spec.name for spec in filter_specs()] == [spec.name for spec in CHAIN]


def test_the_knobs_a_filter_reads_are_the_ones_it_declared():
    assert [spec.options for spec in CHAIN] == [("floaters",), ("holes",), ("triangles",),
                                                ("smooth",)]
    assert {spec.name for spec in CHAIN} == set(FILTERS)


def test_a_knob_outside_its_own_range_is_refused_by_name():
    for knob, bad in [("triangles", -1), ("triangles", 20_000_001), ("floaters", 2.0)]:
        with pytest.raises(ValueError, match=knob):
            MeshFinishOptions(**{knob: bad})


def test_the_declaration_needs_no_compiled_library_to_build_the_flags():
    """A wheel that is only needed to reduce must not be needed to offer reducing."""
    probe = subprocess.run(
        [sys.executable, "-c",
         "import sys; import thenoise.cli; "
         "print('fast_simplification' in sys.modules)"],
        capture_output=True, text=True, check=True)
    assert probe.stdout.strip() == "False"


def test_the_pane_is_told_how_to_build_each_control():
    described = {entry["name"]: entry for entry in options_schema(MeshFinishOptions)}
    assert set(described) == set(FINISH_NAMES)
    # The slider stops short of twenty million; a request can still name a figure there.
    assert described["triangles"]["ui_max"] < described["triangles"]["max"]
    for entry in described.values():
        assert entry["label"] and entry["type"] in ("number", "integer"), entry
        assert entry["min"] <= entry["default"] <= entry["max"], entry["name"]
        assert 0 < entry["step"] < entry["max"] - entry["min"], entry["name"]


# ------------------------------------------------------------------ the chain


def test_a_chain_nobody_asked_anything_of_hands_back_the_very_mesh():
    cut, observer = sphere_cut(32), _NothingAsked()
    assert finish_mesh(cut, MeshFinishOptions(), observer.check, observer.progress) is cut
    assert observer.stages == []


def test_every_filter_runs_and_the_declared_order_is_kept(monkeypatch):
    seen = []

    def record(name):
        def adapter(mesh, _check, **_knobs):
            seen.append(name)
            return mesh

        return adapter

    for name in FILTERS:
        monkeypatch.setitem(FILTERS, name, record(name))
    cut = sphere_cut(32)
    finish_mesh(cut, MeshFinishOptions(floaters=0.01, triangles=len(cut.faces) // 2,
                                       smooth=0.4),
                (observer := _NothingAsked()).check, observer.progress)
    assert seen == ["floaters", "simplify", "smooth"]
    assert observer.stages == ["finish"] * 3


def test_the_paint_survives_the_whole_pane():
    """The pane's three filters in one go, on a cut that has a piece to lose and a colour."""
    cut = painted(beside_the_shape(sphere_cut(48), tetra()))

    finished = finish_mesh(cut, MeshFinishOptions(floaters=0.01,
                                                  triangles=len(cut.faces) // 2, smooth=0.4),
                           (observer := _NothingAsked()).check, observer.progress)

    assert finished.colors is not None
    assert len(finished.faces) < len(cut.faces)
    assert torch.isin(finished.colors, cut.colors).all()


# ---------------------------------------------------------------- floaters


def test_a_piece_that_is_not_the_shape_is_cut_away():
    """Below a piece's own reach it stays, above it the piece is gone, and the shape is exactly
    what it was."""
    shape, junk = sphere_cut(48), tetra()
    with_piece = beside_the_shape(shape, junk)
    small = diagonal(junk) / diagonal(shape)
    assert pieces(with_piece) == 2
    assert 0.1 < small < 0.2

    assert pieces(drop_islands(with_piece, small / 2)) == 2
    kept = drop_islands(with_piece, small * 2)
    assert pieces(kept) == 1
    assert len(kept.faces) == len(shape.faces)
    assert len(kept.vertices) == len(shape.vertices)
    assert area(kept) == pytest.approx(area(shape), rel=1e-6)


def test_a_thin_part_is_not_dust_how_little_area_it_holds():
    """The ruler is a diagonal because a piece can span the shape and hold almost no area: this
    sheet is 0.02% of it and reaches 58% as far, so an area share would have eaten it."""
    shape = sphere_cut(48)
    corners = torch.tensor([[-0.4, 0.0, 0.0], [0.4, 0.0, 0.0], [0.0, 0.0, 0.001]],
                           dtype=torch.float32)
    sheet = Mesh(corners, torch.tensor([[0, 1, 2]]))
    with_sheet = beside_the_shape(shape, sheet)
    assert area(sheet) < 0.0005 * area(shape)
    assert pieces(drop_islands(with_sheet, 0.5)) == 2
    assert pieces(drop_islands(with_sheet, 0.6)) == 1


def test_two_shapes_reaching_the_same_far_are_both_kept():
    """Two spheres of one request reach equally far: neither is junk at any threshold."""
    two = beside_the_shape(sphere_cut(48), sphere_cut(48))
    assert len(drop_islands(two, 0.9).faces) == len(two.faces)


def test_zero_keeps_every_piece_because_only_the_request_knows():
    with_piece = beside_the_shape(sphere_cut(32), tetra())
    assert drop_islands(with_piece, 0.0) is with_piece


def test_the_whole_ruler_keeps_the_widest_piece_and_only_that():
    """The top of the range is a setting, not an error: one piece always ties the widest."""
    shape = sphere_cut(32)
    kept = drop_islands(beside_the_shape(shape, tetra()), 1.0)
    assert pieces(kept) == 1
    assert len(kept.faces) == len(shape.faces)


def test_an_empty_cut_needs_no_components():
    empty = Mesh(torch.zeros((0, 3)), torch.zeros((0, 3), dtype=torch.long))
    assert drop_islands(empty, 0.01) is empty


def strip(triangles: int) -> Mesh:
    """Triangles in a row, neighbours sharing an edge: one piece, and a label entering at one
    end has the whole strip to cross before it reaches the other."""
    vertices = torch.tensor([[float(one // 2), float(one % 2), 0.0]
                             for one in range(triangles + 2)], dtype=torch.float32)
    return Mesh(vertices, torch.tensor([[one, one + 1, one + 2] for one in range(triangles)]))


def test_a_strip_long_enough_to_crawl_is_still_one_piece(monkeypatch):
    """The pathology the rounds cannot be trusted with: a chain of triangles, where a label
    advances a little each round. Bounded, and the pieces are still exactly right."""
    strand = strip(2000)
    assert pieces(strand) == 1
    monkeypatch.setattr(cleanup, "ROUNDS", 3)
    assert pieces(drop_islands(strand, 0.0001)) == 1
    assert pieces(drop_islands(strand, 0.5)) == 1


def test_the_round_budget_costs_the_partition_nothing(monkeypatch):
    """The bound on the rounds is a promise about time, not about the answer: whatever the
    rounds left apart is merged exactly, so one round and thirty give the same pieces."""
    shape, junk = sphere_cut(48), tetra()
    with_piece = beside_the_shape(shape, junk)
    share = diagonal(junk) / diagonal(shape) * 2
    monkeypatch.setattr(cleanup, "ROUNDS", 1)
    assert pieces(drop_islands(with_piece, share)) == 1
    assert len(drop_islands(with_piece, share).faces) == len(shape.faces)


def test_the_pairs_handed_to_the_kernel_are_exactly_the_mesh_edges():
    """One pair per face per edge, undirected, in int32. The kernel is fed the duplicates
    because they measured faster than a deduplicated list, so the list still has to say
    nothing more and nothing less than the surface."""
    cut = sphere_cut(32)
    pairs = cleanup._pairs(cut.faces)

    assert pairs.dtype == torch.int32
    assert pairs.shape == (3 * len(cut.faces), 2)
    truth = set()
    for a, b, c in cut.faces.tolist():
        truth.update({(min(a, b), max(a, b)), (min(b, c), max(b, c)), (min(c, a), max(c, a))})
    assert {(int(a), int(b)) for a, b in pairs.tolist()} == truth
    assert int(pairs.max()) == int(cut.faces.max())


def test_the_kernel_is_handed_the_graph_the_rounds_read(monkeypatch):
    """The accelerator answers through a kernel no test host can run, so a union-find stands
    in over the very pairs we would send: the pieces it finds have to be the pieces the
    rounds find, compared per vertex on the smallest vertex its piece reaches."""
    shape, junk = sphere_cut(48), tetra()
    with_piece = beside_the_shape(shape, junk)
    nodes = len(with_piece.vertices)

    def answer(edges, num_nodes):
        assert edges.dtype == torch.int32 and edges.shape[1] == 2
        parent = list(range(num_nodes))

        def find(one):
            while parent[one] != one:
                parent[one] = parent[parent[one]]
                one = parent[one]
            return one

        for a, b in edges.tolist():
            parent[max(find(a), find(b))] = min(find(a), find(b))
        return torch.tensor([find(one) for one in range(num_nodes)], dtype=torch.long,
                            device=edges.device)

    kernel = types.ModuleType("comfy_kitchen")
    kernel.connected_components = answer
    monkeypatch.setitem(sys.modules, "comfy_kitchen", kernel)

    rounds = cleanup._components(with_piece.faces, nodes)
    assert pieces(with_piece) == int(torch.unique(rounds).numel()) == 2
    assert torch.equal(_reaches(rounds), _reaches(cleanup._kernel_labels(with_piece.faces,
                                                                        nodes)))


def _reaches(labels: torch.Tensor) -> torch.Tensor:
    """Per vertex the smallest vertex its piece reaches: the footing two labelings can be
    compared on, since a merge is free to have kept either label."""
    lowest = labels.new_full((labels.numel(),), labels.numel())
    lowest.scatter_reduce_(0, labels, torch.arange(labels.numel()), reduce="amin")
    return lowest[labels]


# ------------------------------------------------------------- the reduction


def test_the_budget_is_met_and_the_surface_stays_closed():
    cut = sphere_cut(64)
    budget = len(cut.faces) // 4
    reduced = reduce_to(cut, budget)
    assert len(reduced.faces) == budget
    assert torch.equal(edge_multiplicity(reduced.faces),
                       torch.full_like(edge_multiplicity(reduced.faces), 2))
    assert float(reduced.signed_volume()) == pytest.approx(float(cut.signed_volume()), rel=0.01)


def test_a_hundredth_of_the_cut_still_holds_a_closed_shape():
    """The floor of the ladder: a million triangles to ten thousand still encloses."""
    cut = sphere_cut(128)
    reduced = reduce_to(cut, len(cut.faces) // 100)
    assert torch.equal(edge_multiplicity(reduced.faces),
                       torch.full_like(edge_multiplicity(reduced.faces), 2))
    assert float(reduced.signed_volume()) == pytest.approx(float(cut.signed_volume()), rel=0.05)


def test_keeping_everything_hands_back_the_very_mesh():
    """No budget is 0, and a cut already under its budget is no reason to touch it."""
    cut = sphere_cut(32)
    assert reduce_to(cut, 0) is cut
    assert reduce_to(cut, len(cut.faces)) is cut


def test_a_tetrahedron_is_the_least_a_closed_shape_can_be():
    """Every collapse opens it, so the smallest closed piece is handed back whole."""
    cut = tetra()
    assert reduce_to(cut, 1) is cut


def test_a_budget_below_the_least_a_shape_can_be_still_hands_back_a_shape():
    cut = beside_the_shape(tetra(), tetra((4.0, 4.0, 4.0)))
    reduced = reduce_to(cut, 2)
    assert 0 < len(reduced.faces) <= len(cut.faces)


def test_a_reduced_surface_keeps_the_colour_of_the_vertex_that_stayed():
    cut = painted(sphere_cut(64))

    reduced = reduce_to(cut, 0.25)

    assert reduced.colors is not None
    assert torch.isin(reduced.colors, cut.colors).all()


def test_a_reduction_of_an_uncoloured_cut_invents_no_colour():
    assert reduce_to(sphere_cut(32), 0.5).colors is None


def test_the_mesh_comes_back_the_kind_the_cut_was():
    """The library works in float64 on the host; the writers see what they saw before."""
    cut = sphere_cut(32)
    reduced = reduce_to(cut, 0.5)
    assert (reduced.vertices.dtype, reduced.faces.dtype) == (cut.vertices.dtype,
                                                            cut.faces.dtype)
    assert reduced.vertices.device == cut.vertices.device


# ---------------------------------------------------------------- the relaxation

CELL = 0.05


def sheet(side=17) -> Mesh:
    """A flat grid in the XZ plane: the one shape whose every wavelength is known exactly."""
    lattice = torch.arange(side, dtype=torch.float32) * CELL
    x, z = torch.meshgrid(lattice, lattice, indexing="ij")
    points = torch.stack((x, torch.zeros_like(x), z), dim=-1).reshape(-1, 3)
    faces = []
    for i in range(side - 1):
        for j in range(side - 1):
            corner = i * side + j
            faces += [[corner, corner + 1, corner + side + 1],
                      [corner, corner + side + 1, corner + side]]
    return Mesh(points, torch.tensor(faces, dtype=torch.long))


def fold(lying: Mesh, cells: int, height=0.01) -> Mesh:
    """``lying`` folded into a wave ``cells`` of it wide: roughness measured the way a cut's is."""
    points = lying.vertices.clone()
    lattice = (points[:, 0] + points[:, 2]) / CELL
    points[:, 1] = torch.sin(math.pi * lattice / cells) * height
    return Mesh(points, lying.faces)


def _interior(lying: Mesh):
    """The sheet's points that are not its rim: the rim has no cross edges, so it is held."""
    flat = lying.vertices[:, (0, 2)]
    reach = lying.vertices.amax(dim=0)
    return (flat > 0).all(dim=1) & (flat < reach[[0, 2]]).all(dim=1)


def heave(waving: Mesh) -> float:
    """How far the middle of a folded sheet stands out of its plane; the held rim says nothing."""
    return waving.vertices[_interior(waving), 1].abs().mean().item()


def cube(size=0.3, resolution=64) -> Mesh:
    """A closed box, whose every edge is a corner the smoothing must answer for."""
    def faces_outward(points):
        near = points.abs() - size
        inside = torch.maximum(torch.maximum(near[:, 0], near[:, 1]), near[:, 2])
        return torch.where(inside > 0, near.clamp(min=0).norm(dim=-1), inside)

    return extract_surface(sample_sdf(faces_outward, resolution, device="cpu", bounds=1.0,
                                      level=0.0, start=8))


def roughen(shape: Mesh, amount=0.0008, seed=7) -> Mesh:
    """The surface wobbling by ``amount``; per-point dice is harsher than a real cut."""
    drawn = torch.Generator().manual_seed(seed)
    return Mesh(shape.vertices + torch.randn(shape.vertices.shape, generator=drawn) * amount,
                shape.faces)


_nothing_asked = lambda: None


def _boom():
    raise AssertionError("a filter at rest asks nothing of anyone")


def test_a_ripple_two_cells_wide_is_eased_out_of_the_surface():
    """What a cut leaves is roughness a cell or two wide: the wavelength a round erases fastest."""
    waving = fold(sheet(), cells=2)
    eased = relax_surface(waving, 0.4, _nothing_asked)
    assert heave(eased) < heave(waving) * 0.3


def test_a_ripple_wide_as_the_shape_stays_because_it_is_the_shape():
    """A knob that could flatten a shape's own form would be a shape editor, not a finish."""
    waving = fold(sheet(), cells=16)
    eased = relax_surface(waving, 1.0, _nothing_asked)
    assert heave(eased) > heave(waving) * 0.75


def test_a_cube_relaxes_its_faces_and_keeps_its_corners():
    """A corner averaged with both faces either side drifts inward, which rounds a cube away."""
    wobbling = roughen(cube())
    eased = relax_surface(wobbling, 1.0, _nothing_asked)
    across = wobbling.vertices.max(dim=0).values - wobbling.vertices.min(dim=0).values
    eased_across = eased.vertices.max(dim=0).values - eased.vertices.min(dim=0).values
    assert torch.allclose(across, eased_across, rtol=0.01)
    moved = (eased.vertices - wobbling.vertices).norm(dim=-1)
    assert int((moved > 1e-5).sum()) > wobbling.vertices.shape[0] // 2
    assert int((moved == 0.0).sum()) > 0, "nothing was held at a crease"


def test_the_surface_it_was_handed_is_left_as_it_was():
    wobbling = roughen(sphere_cut(32))
    points = wobbling.vertices.clone()
    relax_surface(wobbling, 1.0, _nothing_asked)
    assert torch.equal(wobbling.vertices, points)


def test_an_eased_surface_keeps_every_colour_it_was_handed():
    cut = painted(roughen(sphere_cut(32)))

    eased = relax_surface(cut, 1.0, _nothing_asked)

    assert torch.equal(eased.colors, cut.colors)
    assert not torch.equal(eased.vertices, cut.vertices)


def test_zero_asks_for_the_very_mesh():
    cut = sphere_cut(32)
    assert relax_surface(cut, 0.0, _boom) is cut


def test_the_rounds_a_request_costs_are_its_own_and_bounded():
    """Time follows the request and stops somewhere: the knob buys rounds, one pass each."""
    for strength, wanted in ((0.01, 1), (0.4, math.ceil(0.4 * MAX_ROUNDS)),
                             (1.0, MAX_ROUNDS)):
        asked = []
        relax_surface(sphere_cut(32), strength, lambda: asked.append(1))
        assert len(asked) == wanted


def test_a_canceled_request_stops_at_the_next_round():
    """The rounds are the only long thing here, so every one of them asks first."""
    class Stopped(Exception):
        pass

    class Third:
        calls = 0

        def __call__(self):
            self.calls += 1
            if self.calls == 3:
                raise Stopped

    ticker = Third()
    with pytest.raises(Stopped):
        relax_surface(sphere_cut(64), 1.0, ticker)
    assert ticker.calls == 3


# ---------------------------------------------------------------- the request


def test_the_finish_knobs_come_in_flat_and_leave_as_one_object():
    resolved = MeshSpec(image=b"x", floaters=0.01,
                               triangles=25_000).resolve(DEFAULTS,
                                                    FakeShapeModel.MESH_KNOBS)
    assert resolved.finish == MeshFinishOptions(floaters=0.01, triangles=25_000)


def test_a_model_that_names_its_own_budget_is_held_to_it():
    """What a surface cut weighs is the model's business; a request that writes 0 still
    means keep everything, so only a knob the request never carried falls back."""
    own = {**DEFAULTS, "triangles": 50_000}
    assert MeshSpec(image=b"x").resolve(own, FakeShapeModel.MESH_KNOBS).finish.triangles == 50_000
    assert MeshSpec(image=b"x", triangles=0).resolve(own,
                                FakeShapeModel.MESH_KNOBS).finish.triangles == 0


def test_a_request_that_said_nothing_leaves_the_mesh_alone():
    assert MeshSpec(image=b"x").resolve(DEFAULTS,
                         FakeShapeModel.MESH_KNOBS).finish == MeshFinishOptions()


def test_a_number_the_field_cannot_hold_is_refused_before_anything_loads():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        MeshSpec(image=b"x", triangles=-1)


def test_the_knobs_read_off_anything_that_carries_them():
    class Holder:
        floaters = 0.02
        holes = 0.1
        triangles = 120_000
        smooth = 0.5

    assert flat_options(Holder()) == {"floaters": 0.02, "holes": 0.1, "triangles": 120_000,
                                      "smooth": 0.5}
    assert set(FINISH_NAMES) == {"floaters", "holes", "triangles", "smooth"}


def test_every_filter_knob_lands_where_a_slider_can_put_it():
    """The pane counts whole ticks of the step, so both edges of a knob's range have to sit on
    that grid: a min of 0.001 with step 0.01 would tick to a tenth of a step, and a rounded min
    is a slider offering a value the server rejects."""
    for holder in (MeshFinishOptions, PostprocessOptions):
        for entry in options_schema(holder):
            if entry["type"] != "number":
                continue
            ticks = 10 ** min(6, len(str(entry["step"]).partition(".")[2]))
            low = entry.get("ui_min", entry["min"])
            for value in (entry["default"], low, entry.get("ui_max", entry["max"])):
                assert abs(value * ticks - round(value * ticks)) < 1e-9, (
                    f"{holder.__name__}.{entry['name']} cannot be ticked to {value}")


def test_the_chooser_keeps_a_small_cut_in_this_process(monkeypatch):
    """A child process pays for its imports, so it is only worth one filter's worth of work."""
    from thenoise.mesh.finish import separate

    def no_child(*args, **kwargs):
        raise AssertionError("a child process for a cut this small")

    monkeypatch.setattr(separate, "finish_apart", no_child)
    cut = sphere_cut(32)
    assert finish(cut, MeshFinishOptions(triangles=len(cut.faces) // 2),
                  lambda: None, lambda *a: None).faces.shape[0] < cut.faces.shape[0]


def test_a_big_chain_gives_the_same_answer_from_the_other_process():
    cut = painted(beside_the_shape(sphere_cut(48), tetra()))
    options = MeshFinishOptions(floaters=0.01, triangles=len(cut.faces) // 2, smooth=0.4)
    here = finish_mesh(cut, options, lambda: None, lambda *a: None)

    observer = _NothingAsked()
    apart = finish_apart(cut, options, observer.check, observer.progress)

    assert apart.faces.shape == here.faces.shape
    assert apart.colors.shape == here.colors.shape
    assert observer.stages == ["finish"] * 3


def test_a_canceled_run_does_not_wait_for_the_child():
    from thenoise.jobs import Cancellation, JobCancelled

    token = Cancellation()
    token.cancel()
    cut = sphere_cut(32)
    with pytest.raises(JobCancelled):
        finish_apart(cut, MeshFinishOptions(triangles=len(cut.faces) // 2), token.check,
                     lambda *a: None)


# ---------------------------------------------------------------- openings a cut leaves
def punched(shape: Mesh, *windows: Tuple[Tuple[float, float, float], float]) -> Mesh:
    """The cut without the faces whose centre falls in a window: openings to close.

    A window is where the decoder predicted no crossing on any axis, which is how the real
    holes arrive: flat-sided, and with rim positions the surface already has.
    """
    corner = shape.corners().mean(dim=1)
    gone = torch.zeros(corner.shape[0], dtype=torch.bool)
    for centre, across in windows:
        gone |= ((corner - torch.tensor(centre, dtype=corner.dtype)).abs()
                 < across / 2).all(dim=1)
    return Mesh(shape.vertices, shape.faces[~gone], shape.colors)


def volume(mesh: Mesh) -> float:
    """Signed volume, so a bridge wound the wrong way shows as less rather than more."""
    corner = mesh.corners().double()
    return float(torch.linalg.det(torch.stack([corner[:, 0], corner[:, 1], corner[:, 2]],
                                              dim=1)).sum() / 6.0)


def test_an_opening_is_walked_as_one_rim():
    whole, hole = sphere_cut(), punched(sphere_cut(), ((0.0, 0.0, 0.4), 0.25))
    assert not (edge_multiplicity(hole.faces) == 2).all()
    rims = open_rims(hole)
    assert len(rims) == 1 and len(rims[0]) > 3
    assert set(rims[0]) <= set(hole.faces.flatten().tolist())


def test_a_bridge_closes_the_surface_it_spans():
    whole = sphere_cut()
    hole = punched(whole, ((0.0, 0.0, 0.4), 0.25))
    closed = fill_holes(hole, 1.0)
    assert (edge_multiplicity(closed.faces) == 2).all()
    assert closed.faces.shape[0] == hole.faces.shape[0] + len(open_rims(hole)[0]) - 2
    assert torch.equal(closed.vertices, whole.vertices), "a bridge borrows its rim's positions"


def test_a_bridge_is_wound_the_way_the_surface_it_closes_is():
    whole = sphere_cut()
    hole = punched(whole, ((0.0, 0.0, 0.4), 0.25))
    closed = fill_holes(hole, 1.0)
    assert volume(hole) < volume(closed)
    assert volume(closed) == pytest.approx(volume(whole), rel=0.02)


def test_the_knob_is_the_widest_opening_worth_closing():
    small = ((0.0, 0.0, 0.4), 0.05)
    wide = ((0.3, 0.0, 0.28), 0.3)
    shape = sphere_cut()
    both = punched(shape, small, wide)
    assert len(open_rims(both)) == 2

    only_small = fill_holes(both, 0.1)
    assert (edge_multiplicity(only_small.faces) != 2).any(), "the wide opening stays open"
    assert len(open_rims(only_small)) == 1

    nothing = fill_holes(both, 0.0)
    assert nothing.faces.shape == both.faces.shape


def test_the_default_closes_the_gaps_a_cut_leaves_and_no_other():
    """One default for both: a gap of a few voxel edges goes, an opening of a fifth of the
    shape does not, and nobody has to know the knob exists for that."""
    whole = sphere_cut()
    small = punched(whole, ((0.0, 0.0, 0.4), 0.02))
    assert (edge_multiplicity(fill_holes(small, MeshFinishOptions().holes).faces) == 2).all()

    big = punched(whole, ((0.0, 0.0, 0.4), 0.2))
    assert fill_holes(big, MeshFinishOptions().holes).faces.shape == big.faces.shape


def test_a_bridge_wears_the_colours_of_its_rim():
    hole = punched(painted(sphere_cut()), ((0.0, 0.0, 0.4), 0.25))
    closed = fill_holes(hole, 1.0)
    assert closed.colors is hole.colors and closed.colors.shape == hole.colors.shape


def test_a_rim_touching_itself_bounds_nothing():
    """Two openings meeting at one position leave a walk with two ways round; closing that
    would be inventing which way the surface ran."""
    shape = sphere_cut(32)
    touching = punched(shape, ((0.0, 0.0, 0.4), 0.12), ((0.0845, 0.0, 0.3355), 0.12))
    closed = fill_holes(touching, 1.0)
    assert not (edge_multiplicity(touching.faces) == 2).all()
    assert closed.faces.shape[0] >= touching.faces.shape[0]
