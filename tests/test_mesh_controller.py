import io
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch
from PIL import Image

from conftest import cut_with_junk
from thenoise.jobs import Cancellation, JobCancelled
from thenoise.mesh.controller import MeshPipelineController
from thenoise.mesh.extract import Mesh
from thenoise.mesh.finish.chain import finish_mesh
from thenoise.mesh.options import CONDITION, CUT, SAMPLING
from thenoise.mesh.spec import MeshSpec
from thenoise.models.base import Conditioning
from thenoise.models.config import SamplingParams
from thenoise.models.mesh_base import MeshModel, Phase, picture_room
from thenoise.utils.attention import ATTENTION_METHODS

PNG = io.BytesIO()
Image.new("RGB", (24, 16), (3, 4, 5)).save(PNG, format="PNG")
PNG = PNG.getvalue()

OTHER = io.BytesIO()
Image.new("RGB", (24, 16), (9, 9, 9)).save(OTHER, format="PNG")
OTHER = OTHER.getvalue()

DEFAULTS = {
    # The base's own prefs, so a preference added to every medium needs no line here.
    **MeshModel.DEFAULT_PREFS,
    "steps": 3,
    "guidance_scale": 5.0,
    "latents": 6,
    "octree_resolution": 16,
    "bounds": 1.0,
    "mc_level": 0.0,
}


@dataclass(frozen=True)
class FakeSamplingParams(SamplingParams):
    num_latents: int = field(kw_only=True)


def picture(bytes_=PNG):
    return {"image": bytes_}


def triangle_mesh() -> Mesh:
    return Mesh(vertices=torch.tensor([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, -1.0]]),
                faces=torch.tensor([[0, 1, 2]]))


class FakeMemory:
    """Which weights a stage held, and when: a step outside its stage is on evicted memory."""

    def __init__(self, events=None):
        self.held: list[tuple[str, ...]] = []
        self.sized: list[tuple[tuple[str, ...], int]] = []
        self.events = events if events is not None else []

    @contextmanager
    def stage(self, *names, pixels):
        assert pixels > 0
        self.sized.append((names, pixels))
        self.held.append(names)
        self.events.append("hold:" + "+".join(names))
        try:
            yield type("S", (), {"run": staticmethod(lambda work, *a, **k: work(*a, **k))})
        finally:
            self.events.append("release:" + "+".join(names))


class FakeShapeModel(MeshModel):
    """A shape model with the checkpoints left out: the same contract, nothing loaded."""

    name = "fake-shape"
    ATTENTION_METHODS = ATTENTION_METHODS
    lora_dir = "/loras"
    DEFAULT_PREFS = DEFAULTS
    checkpoint_prefs: dict = {}
    MESH_FIELDS = ("scale", "latents", "octree_resolution", "bounds", "mc_level")
    MESH_PHASES = (
        Phase(CONDITION, ("conditioner",), "condition", picture_room,
              reads=("guidance_scale",)),
        Phase(SAMPLING, ("dit",), "solve",
              reads=("seed", "steps", "sigmas", "flow_shift", "sampler", "attention",
                     "lora_specs")),
        Phase(CUT, ("codec",), "cut"),
    )
    dtype = torch.float32
    device = "cpu"

    def __init__(self, cancel_during=None, caps=None):
        self.events: list[str] = []
        self.memory = FakeMemory(self.events)
        self.dit = object()
        self.lora_calls: list[tuple] = []
        self.seen_args = []
        self.seen_pictures: list = []
        self.seen_t: list[float] = []
        self.cuts: list[dict] = []
        self.cancel_during = cancel_during
        self.token = None
        # How many views a model takes is its own, so a test says which model it means.
        self.caps = caps if caps is not None else {"i2d": True, "mv2d": 4, "t2d": False}

    def capability(self, medium):
        return dict(self.caps)

    def list_loras(self):
        return []

    def switch_loras(self, specs, component, role):
        self.events.append(f"loras:{role}")
        self.lora_calls.append((role, component, tuple(specs or ())))

    def encode_prompt(self, args):
        self.events.append("encode")
        # The real read a picture-conditioned adapter makes, so the container the medium
        # hands over is under test here and not only its contents.
        self.seen_pictures.append(self.conditioned_images(args))
        return Conditioning(cond=torch.zeros(1, 4, 8), null=torch.ones(1, 4, 8))

    def mesh_work(self, fields):
        return fields["latents"]

    def mesh_sampling_params(self, resolved):
        return FakeSamplingParams(**self.sampling_fields(resolved),
                                  num_latents=resolved.fields["latents"])

    def init_latents(self, params):
        self.events.append("init")
        return torch.zeros(1, params.num_latents, 4)

    def fuse_text(self, cond):
        return cond

    def begin_sampling(self, schedule):
        pass

    def schedule(self, params):
        from thenoise.samplers import sigma_steps
        return sigma_steps([1.0, 0.0], torch.device("cpu"), torch.float32)

    def denoise_step(self, latents, t, cond, guidance_scale, i):
        self.events.append("step")
        self.seen_t.append(float(t))
        if self.cancel_during == "step":
            self.token.cancel()
        return torch.zeros_like(latents)

    def decode_mesh(self, latents, fields):
        self.events.append("decode")
        self.cuts.append(fields)
        return triangle_mesh()


def render(model, progress=lambda *a: None, **overrides):
    controller = MeshPipelineController(model)
    resolved = controller.resolve(MeshSpec(**{**picture(), **overrides}))
    out = Path(f"/tmp/thenoise-mesh-{len(model.events)}.{resolved.output_format}")
    out.unlink(missing_ok=True)
    model.token = Cancellation()
    controller.render(resolved, model.token, progress, out)
    return out


def test_a_shape_reports_the_parts_of_itself_that_would_otherwise_be_silent():
    """A job that says nothing while it cuts the volume is a hang to whoever watches it."""
    seen = []
    model = FakeShapeModel()
    render(model, progress=lambda stage, *_: seen.append(stage))
    assert seen[0] == "conditioning"
    assert seen[-1] == "cutting", "the volume must not be reported as the solver's last step"
    assert "sampling" in seen[1:-1]


def test_the_three_components_are_brought_in_the_order_the_pipeline_needs_them():
    """The noise is drawn inside the step that walks it, so a cached step never draws it."""
    model = FakeShapeModel()
    render(model)
    assert model.memory.held == [("conditioner",), ("dit",), ("codec",)]
    assert model.events == ["hold:conditioner", "encode", "release:conditioner",
                            "hold:dit", "loras:dit", "init", "step", "release:dit",
                            "hold:codec", "decode", "release:codec"]


def test_a_resolved_request_reaches_the_volume_fields():
    """The cut is asked with the run's numbers, in the shape the model reads them in."""
    model = FakeShapeModel()
    render(model, octree_resolution=48, bounds=1.25, mc_level=0.01)
    assert model.cuts[0]["octree_resolution"] == 48
    assert model.cuts[0]["bounds"] == 1.25
    assert model.cuts[0]["mc_level"] == 0.01


def test_a_ladder_the_request_asked_for_is_the_ladder_the_shape_walks():
    """The grid reaches the solver itself, not just the echo of the request."""
    model = FakeShapeModel()
    render(model, sigmas=[1.0, 0.5])
    assert model.seen_t == [1.0, 0.5], "not the single rung the adapter would answer"


def test_the_pictures_reach_the_conditioner_as_one_request():
    model = FakeShapeModel()
    render(model)
    assert [len(pictures) for pictures in model.seen_pictures] == [1]


def test_views_reach_the_conditioner_in_the_order_they_were_sent():
    model = FakeShapeModel()
    render(model, image=[PNG, OTHER])
    assert [tuple(image.getpixel((0, 0))) for image in model.seen_pictures[0]] \
        == [(3, 4, 5), (9, 9, 9)]


def test_more_views_than_the_model_numbers_are_refused():
    model = FakeShapeModel()
    with pytest.raises(ValueError, match="at most 4 views"):
        MeshPipelineController(model).resolve(
            MeshSpec(image=[PNG] * 5))


def test_a_model_with_no_multi_view_tower_refuses_the_second_picture():
    """A quietly dropped image is a shape nobody asked for: refused, not ignored."""
    one_picture = FakeShapeModel(caps={"i2d": True, "t2d": False})
    with pytest.raises(ValueError, match="no multi-view tower"):
        MeshPipelineController(one_picture).resolve(MeshSpec(image=[PNG, OTHER]))


def test_the_file_is_the_container_the_request_asked_for(tmp_path):
    controller = MeshPipelineController(FakeShapeModel())
    for fmt, head in (("glb", b"glTF"), ("obj", b"v ")):
        resolved = controller.resolve(MeshSpec(output_format=fmt, **picture()))
        out = tmp_path / f"shape.{fmt}"
        controller.render(resolved, Cancellation(), lambda *a: None, out)
        assert out.read_bytes().startswith(head)


def test_a_cancelled_request_never_reaches_the_volume():
    model = FakeShapeModel(cancel_during="step")
    with pytest.raises(JobCancelled):
        render(model)
    assert "decode" not in model.events


def test_the_conditioning_of_a_repeated_picture_is_encoded_once():
    model = FakeShapeModel()
    controller = MeshPipelineController(model)
    for _ in range(2):
        controller.render(controller.resolve(MeshSpec(**picture(), seed=1)),
                          Cancellation(), lambda *a: None, Path("/tmp/mesh-a.glb"))
    assert model.events.count("encode") == 1


def test_a_different_picture_is_not_the_previous_ones_conditioning():
    model = FakeShapeModel()
    controller = MeshPipelineController(model)
    for data in (PNG, OTHER):
        controller.render(controller.resolve(MeshSpec(**picture(data))),
                          Cancellation(), lambda *a: None, Path("/tmp/mesh-b.glb"))
    assert model.events.count("encode") == 2


def test_a_shape_needs_a_picture_because_there_is_nothing_else_to_condition_on():
    controller = MeshPipelineController(FakeShapeModel())
    with pytest.raises(ValueError, match="does not support t2d"):
        controller.resolve(MeshSpec())


def test_the_requests_own_checks_run_before_anything_is_loaded():
    controller = MeshPipelineController(FakeShapeModel())
    with pytest.raises(ValueError, match="sampler"):
        controller.resolve(MeshSpec(sampler="nope", **picture()))
    with pytest.raises(ValueError, match="text_encoder"):
        controller.resolve(MeshSpec(lora_specs={"text_encoder": ["x.safetensors"]},
                                    **picture()))


class _TwoPieceModel(FakeShapeModel):
    """A codec whose cut has a piece of its own next to the shape."""

    def decode_mesh(self, latents, fields):
        self.events.append("decode")
        self.cut = cut_with_junk()
        return self.cut


def _obj_counts(path: Path) -> tuple[int, int]:
    lines = path.read_text().splitlines()
    return (sum(1 for line in lines if line.startswith("v ")),
            sum(1 for line in lines if line.startswith("f ")))


def test_the_file_carries_the_finished_mesh_not_the_cut(tmp_path):
    """The junk goes before the budget is taken, and the file is what is left."""
    model = _TwoPieceModel()
    controller = MeshPipelineController(model)
    resolved = controller.resolve(MeshSpec(floaters=0.15, triangles=0.5,
                                           output_format="obj", **picture()))
    out = tmp_path / "shape.obj"
    seen: list[str] = []
    controller.render(resolved, Cancellation(), lambda stage, *rest: seen.append(stage), out)

    shape_faces = len(model.cut.faces) - 4
    finished = finish_mesh(model.cut, resolved.finish, (lambda: None), (lambda _stage: None))
    assert finished.faces.shape[0] == max(4, round(shape_faces * 0.5))
    written_vertices, written_faces = _obj_counts(out)
    assert written_faces == finished.without_degenerate().faces.shape[0]
    assert written_vertices < len(model.cut.vertices)
    assert [one for one in seen if one == "finish"] == ["finish", "finish"]


def test_a_named_shape_lora_reaches_the_transformer_that_can_wear_it():
    """`lora_specs` are keyed by role, so a lookup by another name loads nothing."""
    model = FakeShapeModel()
    render(model, lora_specs=["x.safetensors"])
    assert model.lora_calls == [("dit", model.dit, ("x.safetensors",))]


def test_a_lora_is_switched_while_the_transformer_is_held():
    """Switching bakes weights in and may requantize, so the stage must be holding them."""
    model = FakeShapeModel()
    render(model, lora_specs=["x.safetensors"])
    events = model.events
    assert events.index("hold:dit") < events.index("loras:dit") < events.index("step")


def test_a_shape_with_no_lora_clears_the_previous_shapes():
    """A model instance is reused between jobs, so empty roles are offered none."""
    model = FakeShapeModel()
    render(model)
    assert model.lora_calls == [("dit", model.dit, ())]


def test_loras_without_a_directory_to_read_them_from_are_refused():
    model = FakeShapeModel()
    model.lora_dir = None
    controller = MeshPipelineController(model)
    resolved = controller.resolve(MeshSpec(lora_specs={"dit": ["x.safetensors"]},
                                           **picture()))
    with pytest.raises(ValueError, match="--lora-dir"):
        controller.render(resolved, Cancellation(), lambda *a: None,
                          Path("/tmp/mesh-lora.glb"))


def renders(model, *requests):
    """One controller over several requests, which is the only way a cache shows at all.

    A request without a seed draws one before the key is built, so none would ever hit.
    """
    controller = MeshPipelineController(model)
    for count, one in enumerate(requests):
        resolved = controller.resolve(MeshSpec(**{**picture(), "seed": 1, **one}))
        controller.render(resolved, Cancellation(), lambda *a: None,
                          Path(f"/tmp/thenoise-mesh-cache-{count}"
                               f".{resolved.output_format}"))
    return model.events


def test_a_shape_asked_for_twice_is_neither_conditional_nor_cut_again():
    model = FakeShapeModel()
    events = renders(model, {}, {})
    assert events.count("encode") == events.count("step") == events.count("decode") == 1


def test_a_finer_grid_cuts_again_from_the_latents_it_already_has():
    model = FakeShapeModel()
    events = renders(model, {}, {"octree_resolution": 32})
    assert events.count("step") == 1, "the solver's work does not depend on the grid"
    assert [one["octree_resolution"] for one in model.cuts] == [16, 32]


def test_more_tokens_are_another_shape_and_so_another_cut():
    """The token count belongs to the sampling stage, which is what keys that stage; the cut
    is cut from these latents, so it goes with them."""
    model = FakeShapeModel()
    events = renders(model, {}, {"latents": 12})
    assert events.count("step") == 2
    assert events.count("decode") == 2


@pytest.mark.parametrize("knob", [{"bounds": 0.5}, {"mc_level": 0.1}])
def test_another_volume_or_isovalue_is_another_cut(knob):
    """Both change which points the codec queries: the band is searched around the level."""
    model = FakeShapeModel()
    events = renders(model, {}, knob)
    assert events.count("decode") == 2
    assert events.count("step") == 1


def test_the_scale_the_finish_and_the_format_leave_the_cut_alone():
    """Nothing downstream of the surface reaches back into it."""
    model = FakeShapeModel()
    events = renders(model, {}, {"scale": 2.0}, {"triangles": 0.5},
                     {"floaters": 0.05}, {"output_format": "obj"})
    assert events.count("decode") == 1
    assert events.count("step") == 1


def test_a_request_naming_another_attention_method_inherits_no_latents():
    """A routed attention is a different function over the same rows, so it is keyed."""
    model = FakeShapeModel()
    events = renders(model, {}, {"attention": "full"})
    assert events.count("step") == 2
    assert events.count("decode") == 2


def test_the_same_ladder_twice_is_one_shape_and_another_ladder_is_not():
    """A grid is keyed by its values, not its length: same count, different shape."""
    same = FakeShapeModel()
    assert renders(same, {"sigmas": [1.0, 0.5, 0.25]},
                   {"sigmas": [1.0, 0.5, 0.25]}).count("step") == 3
    other = FakeShapeModel()
    assert renders(other, {"sigmas": [1.0, 0.5, 0.25]},
                   {"sigmas": [1.0, 0.75, 0.25]}).count("step") == 6


def test_the_same_shift_twice_is_one_shape_and_another_shift_is_not():
    """A shift is a different ladder over the same seed, so the latents are not reusable.
    The stub's own ladder is one step long, which is what makes a second visible.
    """
    same = FakeShapeModel()
    assert renders(same, {"flow_shift": 2.0}, {"flow_shift": 2.0}).count("step") == 1
    other = FakeShapeModel()
    assert renders(other, {"flow_shift": 2.0}, {"flow_shift": 4.0}).count("step") == 2


def test_a_model_that_varies_no_scale_still_cuts_and_writes():
    """Nothing in the medium insists on a size it was never allowed to ask about: `scale` is
    a field like any other, so an adapter without one runs, and refuses a request naming it
    rather than answering with a number nobody chose."""
    class NoScale(FakeShapeModel):
        MESH_FIELDS = ("latents", "octree_resolution", "bounds", "mc_level")

    assert render(NoScale()).stat().st_size
    with pytest.raises(ValueError, match="accepts no scale"):
        render(NoScale(), scale=2.0)


def test_a_second_picture_is_not_cut_into_the_shape_the_first_one_left_behind():
    """A new picture may not leave the solver and the cut serving the old one's answers."""
    model = FakeShapeModel()
    events = renders(model, {}, {"image": OTHER})
    assert events.count("step") == 2 and events.count("decode") == 2
