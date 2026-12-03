"""One declared pass, driven through both controllers.

The same questions of each -- residency claim, transform called once, cleaning steps --
because the sharing is the thing that can silently stop being true.
"""
from __future__ import annotations

from conftest import StubModel, StubNetUpscaler, StubVideo, header_of
from thenoise.jobs import Cancellation
from thenoise.models.config import GenerateRequest, ModelConfig
from thenoise.pipeline import PipelineController
from thenoise.upscale import (STRATEGIES, UPSCALER_ROLE, Refine, Strategy, UpscalerSpec)
from thenoise.upscale.pixel import PixelUpscalerManager
from thenoise.video.controller import VideoPipelineController
from thenoise.video.spec import VideoSpec

#: A transform with weights of its own, so the pass's residency claim is observable, and a
#: cleaning long enough to tell from the run it follows.
STRATEGIES["test:driver"] = Strategy(
    2, lambda model, spec: StubNetUpscaler(spec.resolved_scale), roles=(UPSCALER_ROLE,))
PASS = UpscalerSpec("test:driver", refine=Refine(ladder=(0.5, 0.0), steps=1))
CLEAN = PASS.refine.count


class _ClipAdapter(StubVideo):
    """A clip adapter declaring the same pass the still stub declares."""

    name = "stub-clip-with-pass"
    LATENT_UPSCALE = PASS


def _clip(tmp_path, monkeypatch, **asked):
    """Render one clip. Returns the adapter, the residency claims and the progress events."""
    model = _ClipAdapter(config=ModelConfig(
        dit_paths={"": str(tmp_path / "dit")}, vae_path="vae",
        text_encoder_path="te", device="cpu", offload_device="cpu",
        headers={"": header_of(["weight"])}))
    staged = []
    real_stage = model.memory.stage
    monkeypatch.setattr(model.memory, "stage",
                        lambda *names, **kw: staged.append(names) or real_stage(*names, **kw))

    def writing(frames, spec, token, dest, progress):
        # The container's own check, without the container: what the codec handed back has
        # to be the canvas the file says it holds.
        assert all(frame.size == tuple(spec.delivered) for frame in frames)
        dest.write_bytes(b"clip")

    monkeypatch.setattr("thenoise.video.controller.encode_video", writing)
    events = []
    spec = model.resolve_video(VideoSpec(prompt="a fox runs", **asked))
    VideoPipelineController(model).render(spec, Cancellation(),
                                          lambda *event: events.append(event),
                                          tmp_path / "clip.webm")
    return model, staged, events, spec


def _still(monkeypatch, **asked):
    """Generate one image the same way, over the still controller."""
    model = StubModel()
    model.LATENT_UPSCALE = PASS
    staged = []
    real_stage = model.memory.stage
    monkeypatch.setattr(model.memory, "stage",
                        lambda *names, **kw: staged.append(names) or real_stage(*names, **kw))
    PipelineController(model, PixelUpscalerManager(upscaler_dir="", device="cpu")).generate(
        GenerateRequest(prompt="a fox", seed=1, **asked))
    return model, staged


def test_one_declared_pass_runs_one_recipe_in_either_medium(tmp_path, monkeypatch):
    """Both controllers ask for the same weights, the same once, and the same extra steps."""
    steps = 2
    still, still_staged = _still(monkeypatch, width=32, height=32, steps=steps,
                                 upscale=True)
    clip, clip_staged, _, _ = _clip(tmp_path, monkeypatch, steps=steps, upscale=True)

    for staged in (still_staged, clip_staged):
        assert ("dit", "vae", UPSCALER_ROLE) in staged, (
            "the cleaning needs the DiT, the transform its own weights, and a retry "
            "must not be able to squeeze either mid-pass")

    assert still.get_upscaler().calls == 1
    assert clip.get_upscaler().calls == 1
    # The run's own steps, plus the recipe's cleaning, on each side of the seam.
    assert still.calls["denoise_step"] == steps + CLEAN
    assert clip.calls["denoise_step"] == steps + CLEAN


def test_the_clip_counts_its_cleaning_on_the_clock_it_already_runs(tmp_path, monkeypatch):
    """One schedule to completion, spans and cleaning together."""
    _, _, events, spec = _clip(tmp_path, monkeypatch, steps=4, upscale=True)

    sampling = [event for event in events if event[0] == "sampling"]
    assert sampling[-1] == ("sampling", spec.steps + CLEAN, spec.steps + CLEAN)
    assert ("upscaling",) in [event[:1] for event in events]


def test_the_clip_is_delivered_on_the_canvas_the_pass_delivered(tmp_path, monkeypatch):
    """D1: the request's numbers are what the DiT sampled; the file holds the product."""
    _, _, _, spec = _clip(tmp_path, monkeypatch, width=64, height=64, upscale=True)

    assert (spec.width, spec.height) == (64, 64)
    assert spec.delivered == (128, 128)
    # ``writing`` above is what fails the frame if the codec answered another size.


def test_a_declined_pass_leaves_the_clip_at_the_canvas_it_sampled(tmp_path, monkeypatch):
    """The single-stage mode: the whole schedule at the requested canvas, nothing after."""
    model, staged, events, spec = _clip(tmp_path, monkeypatch, steps=3, upscale=False)

    assert spec.plan.passes == () and spec.delivered == (spec.width, spec.height)
    assert UPSCALER_ROLE not in {name for claim in staged for name in claim}
    assert model._upscaler is None, "declining the pass asks for no weights at all"
    assert model.calls["denoise_step"] == 3
    assert not [event for event in events if event[0] == "upscaling"]
