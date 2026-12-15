"""One declared pass, driven through both controllers.

The same questions of each -- residency claim, transform called once, cleaning steps --
because the sharing is the thing that can silently stop being true. And the clip's spans
as a cached stage, since a pass is what a second request can afford on its back.
"""
from __future__ import annotations

import io

from conftest import StubModel, StubNetUpscaler, StubVideo, header_of
from PIL import Image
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


class _KeyedClipAdapter(_ClipAdapter):
    """The same, able to be shown the frame its clip starts on."""

    name = "stub-keyed-clip-with-pass"
    CAPABILITIES = {**_ClipAdapter.CAPABILITIES,
                    "video": {**_ClipAdapter.CAPABILITIES["video"], "i2v": True}}


def _png() -> bytes:
    picture = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(picture, format="PNG")
    return picture.getvalue()


def _clip_stage(tmp_path, monkeypatch, cls=_ClipAdapter):
    """A clip adapter, a controller over it, and the residency claims its renders make."""
    model = cls(config=ModelConfig(
        dit_paths={"": str(tmp_path / "dit")}, vae_path="vae",
        text_encoder_path="te", device="cpu", offload_device="cpu",
        headers={"": header_of(["weight"])}))
    staged = []
    real_stage = model.memory.stage
    monkeypatch.setattr(model.memory, "stage",
                        lambda *names, **kw: staged.append(names) or real_stage(*names, **kw))

    def writing(frames, spec, token, dest, progress, **kw):
        # The container's own check, without the container: what the codec handed back has
        # to be the canvas the file says it holds.
        assert all(frame.size == tuple(spec.delivered) for frame in frames)
        dest.write_bytes(b"clip")

    monkeypatch.setattr("thenoise.video.controller.encode_video", writing)
    return model, VideoPipelineController(model), staged


def _clip(tmp_path, monkeypatch, over=None, **asked):
    """Render one clip. Returns the adapter, the residency claims, the progress events.

    ``over`` is a controller from :func:`_clip_stage`, for a test that wants a second
    request to meet the first one's cache.
    """
    if over is None:
        model, controller, staged = _clip_stage(tmp_path, monkeypatch)
    else:
        controller, staged = over
        model = controller.model
        del staged[:]
    events = []
    # A seed of its own, because a request that names none is a different request every
    # time it is asked -- which is the point, and the reason a cached span needs one.
    asked.setdefault("seed", 1)
    spec = model.resolve_video(VideoSpec(prompt="a fox runs", **asked))
    controller.render(spec, Cancellation(), lambda *event: events.append(event),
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


def test_the_draft_a_run_leaves_answers_the_next_one(tmp_path, monkeypatch):
    """The spans are a stage: a keeper's second request pays for the pass alone.

    The spans walk the same ladder with or without a pass after them, so the plan is not
    in what the slot holds — and the request that has seen the draft can be grown from it.
    """
    steps = 3
    model, controller, staged = _clip_stage(tmp_path, monkeypatch)
    _clip(tmp_path, monkeypatch, over=(controller, staged), steps=steps, upscale=False)
    assert model.calls["denoise_step"] == steps

    _clip(tmp_path, monkeypatch, over=(controller, staged), steps=steps, upscale=True)

    assert model.calls["denoise_step"] == steps + CLEAN, "the spans were not walked twice"
    assert model.calls["init_latents"] == 1, "no noise drawn for a run that did not happen"
    assert model.get_upscaler().calls == 1
    assert ("dit", "vae", UPSCALER_ROLE) in staged


def test_a_draft_can_be_cleaned_for_longer_without_rewalking(tmp_path, monkeypatch):
    """The cleaning's length belongs to the request, so iterating it costs the cleaning."""
    steps = 3
    model, controller, staged = _clip_stage(tmp_path, monkeypatch)
    _clip(tmp_path, monkeypatch, over=(controller, staged), steps=steps, upscale=True)
    walked = model.calls["denoise_step"]

    _clip(tmp_path, monkeypatch, over=(controller, staged), steps=steps, upscale=True,
          refine_steps=CLEAN + 1)

    assert model.calls["denoise_step"] == walked + CLEAN + 1
    assert model.get_upscaler().calls == 2


def test_the_span_slot_holds_the_run_that_produced_it(tmp_path, monkeypatch):
    """Another seed, canvas or length is another draft, so it is walked."""
    steps = 2
    model, controller, staged = _clip_stage(tmp_path, monkeypatch)
    _clip(tmp_path, monkeypatch, over=(controller, staged), steps=steps)
    walked = model.calls["denoise_step"]

    for asked in ({"seed": 7}, {"width": 32}, {"steps": steps + 1}):
        asked = {"steps": steps, **asked}
        _clip(tmp_path, monkeypatch, over=(controller, staged), **asked)
        assert model.calls["denoise_step"] == walked + asked["steps"], asked
        walked = model.calls["denoise_step"]


def test_a_keyed_draft_answers_the_pass_as_well(tmp_path, monkeypatch):
    """Nothing before the spans knows about the plan, which is what makes adding one cheap.

    A pass re-expresses a pinned frame for its own canvas inside the pass, so flipping the
    plan leaves the reference slot's key alone -- and rewriting that slot is what clears
    every slot after it, spans included. A run that has seen the draft grows it for the
    price of the cleaning, and pays for no encode.
    """
    steps = 3
    model, controller, staged = _clip_stage(tmp_path, monkeypatch, cls=_KeyedClipAdapter)
    _clip(tmp_path, monkeypatch, over=(controller, staged), steps=steps,
          upscale=False, image=_png())
    assert model.calls["denoise_step"] == steps

    _clip(tmp_path, monkeypatch, over=(controller, staged), steps=steps,
          upscale=True, image=_png())

    assert model.calls["encode_reference"] == 1, "the encode was not run for the pass"
    assert model.calls["encode_prompt"] == 1
    assert model.calls["denoise_step"] == steps + CLEAN, "and the spans were not walked"
    assert model.calls["init_latents"] == 1
    assert model.get_upscaler().calls == 1
