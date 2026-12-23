"""The video pipeline controller — what ``PipelineController`` is to an image model.

Owns the inference-mode boundary, what a request may ask of the loaded model, the
single-entry cache over the encode stages and the clip latent, which component is resident
for which span and the headroom each stage asks for, progress and cancellation, LoRA
switching, the streamed decode and the container. The adapter keeps the kernels — encode,
seed, schedule, one denoise step, the codec's frames — and knows nothing about jobs or how
long a stage may take, which is also what lets ``Runtime.run`` rebuild an adapter that
reports itself unfit.
"""
from __future__ import annotations

import dataclasses
import io
import logging
from itertools import islice
from pathlib import Path
from typing import Callable, Optional

from thenoise.models.video_base import Condition, Waveform

import torch
from PIL import Image
from tqdm import tqdm

from thenoise.inference import inference
from thenoise.jobs import Cancellation, stepping
from thenoise.models.config import EncodePromptArgs, VideoSamplingParams
from thenoise.samplers import check_sampler, run_schedule, schedule_sigmas, walk
from thenoise.stages import Stages
from thenoise.upscale import run_pass
from thenoise.utils.image_tensor import load_image, pil_to_pixels, pixels_to_pil
from thenoise.utils.media import ReferenceMedia, read_reference
from thenoise.utils.lora_roles import check_lora_roles
from thenoise.utils.pipeline_cache import (PipelineCache, content_digest,
                                       file_digest)
from thenoise.utils import c2s
from thenoise.utils.optimizations import COARSE_PHASE, allowed
from thenoise.video.chain import ChainState, chain_path, dump_chain, load_chain
from thenoise.video.container import encode_video
from thenoise.video.spec import ResolvedVideo, VideoSpec

logger = logging.getLogger(__name__)


class VideoPipelineController:
    """Drives one video adapter through a resolved request."""

    def __init__(self, model):
        self.model = model
        self._cache = PipelineCache()

    # ------------------------------------------------------------ listing
    def list_loras(self) -> list[str]:
        """Available LoRA names."""
        return self.model.list_loras()

    def resolve(self, spec: VideoSpec) -> ResolvedVideo:
        """Refuse what this model cannot serve, then apply its defaults and geometry."""
        model = self.model
        mode = spec.mode
        if mode == "carry":
            return self._resolve_carry(spec)
        if not model.capability("video")[mode]:
            raise ValueError(f"model '{model.name}' does not support {mode}")
        resolved = model.resolve_video(spec)
        # After the merge: a preference can name a solver or a role too.
        check_sampler(resolved.sampler)
        check_lora_roles(resolved.lora_specs, model.lora_components())
        return resolved

    def _resolve_carry(self, spec: VideoSpec) -> ResolvedVideo:
        """A continuation resolves against the clip it continues from: its canvas,
        its tempo, and a head that leaves room for the clip itself.
        """
        model = self.model
        state = load_chain(spec.continuation.from_)
        if state.model != model.name:
            raise ValueError(
                f"continues a clip made by '{state.model}', but the loaded model is"
                f" '{model.name}': a hand-off belongs to its model")
        plan = model.carry_plan()
        if plan is None:
            raise ValueError(f"model '{model.name}' has no carry route: it cannot"
                             " continue a clip")
        # Whether a hand-off needs an anchor is the route's question, not the
        # container's: the concatenating route refuses an anchorless one in
        # carry_condition.
        # The parent's canvas answers an unnamed size, as a reference picture does.
        if spec.width is None or spec.height is None:
            spec = spec.model_copy(update={
                "width": spec.width if spec.width is not None else state.width,
                "height": spec.height if spec.height is not None else state.height})
        resolved = model.resolve_video(spec)
        check_sampler(resolved.sampler)
        check_lora_roles(resolved.lora_specs, model.lora_components())
        if (resolved.width, resolved.height) != (state.width, state.height):
            raise ValueError(
                f"continues a {state.width}x{state.height} clip at"
                f" {resolved.width}x{resolved.height}: a latent cannot be resized,"
                " so a chain keeps its canvas")
        if resolved.fps != state.fps:
            raise ValueError(
                f"continues a {state.fps} fps clip at {resolved.fps} fps: a join has"
                " one tempo, and so does the chain")
        total_t = plan.clip_latent_frames(resolved.frame_count)
        head_t = (plan.default_head if spec.continuation.frames is None
                  else plan.latents_for(spec.continuation.frames))
        sound_t = (plan.default_sound_t if spec.continuation.sound is None
                   else plan.sound_latents_for(spec.continuation.sound))
        if head_t >= total_t:
            raise ValueError(
                f"a {plan.head_pixels(head_t)}-frame carry leaves nothing to deliver:"
                f" the clip is {resolved.frame_count} frames and a head is carried,"
                " not kept")
        if (spec.references or spec.end_image) and not model.capability(
                "video").get("carry_conditions"):
            raise ValueError(
                f"model '{model.name}' continues a clip from its head alone:"
                 " conditions go with a continuation only where the packing has"
                 " anywhere to put them")
        head_px = plan.head_pixels(head_t)
        for guide in spec.references:
            if guide.frame is None:
                continue
            frame = (guide.frame if guide.frame >= 0
                     else resolved.frame_count + guide.frame)
            if frame < head_px:
                raise ValueError(
                    f"a condition anchored at frame {frame} lands inside the"
                    f" {head_px}-frame head: the opening frames are the parent's,"
                    " exact")
        return dataclasses.replace(
            resolved, carry=state, carry_head=head_t, carry_sound_t=sound_t,
            carry_digest=file_digest([spec.continuation.from_]))

    # ---------------------------------------------------------- pipeline cache
    def _cache_key_prompt(self, spec: ResolvedVideo,
                          ref_key: Optional[tuple]) -> tuple:
        """Key for the RAW text conditioning; the fused context is per segment.

        ``ref_key`` keeps a conditioning that saw the reference frames apart from one
        that did not.
        """
        return ("prompt", spec.prompt, spec.negative_prompt, spec.guidance_scale,
                ref_key)

    def _cache_key_reference(self, images: list[Image.Image],
                             spec: ResolvedVideo) -> tuple:
        """Key for the encoded reference latents.

        The clip's length is in it because a codec that concatenates its reference
        encodes it into a clip-long latent, and each reference file's own bytes because a
        reference clip conditions with more than the frame the text encoder is shown.
        """
        return ("reference", self.model.REFERENCE_SIZING, (spec.width, spec.height),
                spec.frame_count, content_digest(images),
                file_digest([guide.media for guide in spec.references]))

    @staticmethod
    def _cache_key_sampling(prompt_key: tuple, params: VideoSamplingParams,
                            spec: ResolvedVideo) -> tuple:
        """Key for the denoise spans: the clip latent as the DiT left it.

        The plan is not in it, which is the point of the slot: the spans walk the same
        ladder whether or not a latent pass follows them, so a request that declined one
        can be finished at the pass's canvas for the price of the cleaning alone. Nor does
        anything upstream of here depend on the plan, which is what keeps a slot written
        later from invalidating the spans: ``store`` clears every slot after the one it
        writes, and the reference encode is upstream of here.

        ``params`` is the whole of what a span consumes besides its conditioning,
        and the LoRAs travel with the role they were asked for, because a span
        switches them per expert. The optimization set travels beside them:
        quantized attention, block-sparse routing and the coarse phase all change
        what a span computes, so two permission sets cannot share a slot. The
        ladder travels beside ``params`` rather than inside it — a grid is the
        run's business, not an adapter's — so two ladders of one count cannot
        share a slot.
        """
        return ("sampling", prompt_key, params, spec.sigmas, spec.optimizations,
                tuple(sorted((role, tuple(specs))
                             for role, specs in spec.lora_specs.items())))

    @staticmethod
    def _reference_images(spec: ResolvedVideo) -> list[Image.Image]:
        """The clip's own frames, [] for text-to-video."""
        return [load_image(io.BytesIO(data))
                for data in (spec.image, spec.end_image) if data is not None]

    def _guides(self, spec: ResolvedVideo) -> list[ReferenceMedia]:
        """The reference conditions, each read from whatever kind of file it arrived as.

        Reading stops where the clip ends, and each frame is fitted on the way in.
        """
        fit = self.model.guide_fit((spec.width, spec.height))
        return [read_reference(guide.media, name=f"reference {index}",
                               max_seconds=spec.frame_count / spec.fps,
                               max_frames=spec.frame_count, fit=fit)
                for index, guide in enumerate(spec.references, 1)]

    # ------------------------------------------------------------ render
    def render(self, spec: ResolvedVideo, token: Cancellation,
               progress: Callable[[str, int, int], None], output: Path) -> None:
        try:
            self._render(spec, token, progress, output)
        finally:
            self.model.clear_video_state()

    def _render(self, spec: ResolvedVideo, token: Cancellation,
                progress: Callable[[str, int, int], None], output: Path) -> None:
        """Encode -> denoise -> decode into ``output``, checking ``token`` throughout.

        The clip latent the DiT hands back is cached, so a request that declined a latent
        pass can be answered with one without walking the spans again.
        """
        model = self.model
        # A frame sizes the stages that hold a frame, at the canvas the DiT samples.
        # Decoding is the model's to size: frames reach the container as they are handed
        # back, but a codec whose decoder runs over the whole clip first holds the whole
        # clip while it does -- and it decodes the canvas the file holds, not this one.
        pixels = spec.width * spec.height
        decoding = model.decoded_pixels(spec)
        passes = spec.plan.pre_decode if spec.plan is not None else ()
        with inference():
            if spec.lora_specs and not model.lora_dir:
                raise ValueError("video LoRAs require --lora-dir")
            params = VideoSamplingParams(
                height=spec.height, width=spec.width, steps=spec.steps, seed=spec.seed,
                guidance_scale=spec.guidance_scale, sampler=spec.sampler,
                frames=spec.frame_count, flow_shift=spec.flow_shift,
                fps=spec.fps,
            )
            images = self._reference_images(spec)
            guides = self._guides(spec)
            posters = [media.frames[0] for media in guides if media.frames]
            ref_key = None
            if spec.carry is not None:
                ref_key = ("carry", spec.carry_digest, spec.carry_head,
                           spec.carry_sound_t,
                           (spec.width, spec.height), spec.frame_count)
                if images or guides:
                    # A continuation may condition on references too; the cached
                    # encoding must know the head it shares a run with.
                    ref_key += ("refs",
                                self._cache_key_reference([*images, *posters], spec),
                                tuple(guide.frame for guide in spec.references))
            elif images or guides:
                ref_key = (self._cache_key_reference([*images, *posters], spec),
                           tuple(guide.frame for guide in spec.references))
            prompt_key = self._cache_key_prompt(spec, ref_key)
            stages = Stages(model, self._cache)

            # Stage 0: the conditions the run steps alongside — a carried head,
            # then keyframes and references beside it where the model allows both.
            ref: tuple[list, list] = ([], [])
            if spec.carry is not None:
                # Anchor and parent tail, laid out the SVI way: a tensor built on
                # the spot, no codec and no cache slot worth a slice.
                arrivals = [model.carry_condition(
                    spec.carry, spec.carry_head, spec.carry_sound_t,
                    model.carry_plan().clip_latent_frames(spec.frame_count))]
                if images or guides:
                    encoded = stages.run(
                        self._encode_references, images, guides, spec,
                        resident=("vae", *(model.audio_components()
                                           if any(m.pcm is not None for m in guides)
                                           else ())),
                        pixels=pixels, cache="reference", key=ref_key)
                    arrivals += encoded[0]
                    ref = (arrivals, encoded[1])
                else:
                    ref = (arrivals, [])
            elif images or guides:
                # The audio codec is only worth bringing in when a reference has a sound
                # to put through it.
                resident = ("vae", *(model.audio_components()
                                     if any(m.pcm is not None for m in guides) else ()))
                ref = stages.run(self._encode_references, images, guides, spec,
                                 resident=resident, pixels=pixels,
                                 cache="reference", key=ref_key)
                token.check()

            # Stage 1: prompt conditioning — text encoder only, and checked after
            # stage 0 because its store clears this one.
            cond_raw = stages.run(
                model.encode_prompt,
                EncodePromptArgs(prompt=spec.prompt, negative_prompt=spec.negative_prompt,
                                 guidance_scale=spec.guidance_scale,
                                 image=images or None, guides=guides),
                resident=("text_encoder",),
                pixels=max(pixels, sum(image.width * image.height
                                       for image in [*images, *posters])),
                cache="prompt", key=prompt_key)
            token.check()

            x = None
            cond = None
            done = 0

            schedule = run_schedule(model, params, spec.sigmas)
            segments = model.segments(params, schedule, spec.guidance_scale)
            # One clock over the spans and whatever cleaning the passes run, so a clip
            # whose recipe is two spans still reports one schedule to completion.
            total_steps = sum(len(segment.steps) for segment in segments) + sum(
                passed.refine.count for passed in passes if passed.refine is not None)
            sampling_key = self._cache_key_sampling(prompt_key, params, spec)

            if self._cache.hit("sampling", sampling_key):
                x = self._cache.get("sampling")
                latents = None
                done = sum(len(segment.steps) for segment in segments)
                progress("sampling", done, total_steps)
                if passes:
                    last = segments[-1]
                    cond = stages.run(self._open_span, spec, last, cond_raw,
                                      resident=(last.stage,), pixels=pixels)
            else:
                latents = model.init_latents(params)
                # The plan covers the first span's steps only: with two
                # experts it is forced to land at the hand-off, so the
                # low-noise one never sees a coarse latent. A single span is
                # the whole descent and lands by itself.
                transition = None
                if COARSE_PHASE in allowed():
                    support = model.c2s_support()
                    if support is None:
                        logger.warning("coarse_phase permitted but model '%s' has no "
                                       "fitted coarse schedule; running dense",
                                       getattr(model, "name", model))
                    elif support.coarse_with_refs or not (ref[0] or ref[1]):
                        view = model.c2s_view(params)
                        target = (view.target if view is not None
                                  else tuple(latents.shape[-3:]))
                        transition = c2s.C2STransition(
                            schedule_sigmas(segments[0].steps), target, support,
                            params.seed, view=view, on_grid=model.on_c2s_grid,
                            land_at_end=len(segments) > 1)
                for index, segment in enumerate(segments):
                    def prepare(segment=segment):
                        nonlocal x, cond
                        cond = self._open_span(spec, segment, cond_raw)

                        # Preparation must happen while the stage is resident.
                        if x is None:
                            # Asked for only by a model that takes reference conditions, so
                            # the ones without them keep their own signature.
                            pinned = {"conditions": ref[1]} if ref[1] else {}
                            x = model.prepare_latent(
                                latents, cond, params, ref=ref[0] or None,
                                ref_method=model.pref("ref_method"), **pinned,
                            )
                            if transition is not None:
                                # after prepare: the move callback rebuilds the
                                # packing it finds already standing.
                                x = transition.open(x)

                    x = stages.run(
                        lambda: self._denoise(
                            x, segment, cond, params, token,
                            progress, done, total_steps,
                            transition if index == 0 else None,
                        ),
                        resident=(segment.stage,),
                        pixels=pixels,
                        prepare=prepare,
                    )

                    done += len(segment.steps)

                self._cache.store("sampling", sampling_key, x)

            # Fitted at the canvas the spans sampled; a pass re-expresses them at its own.
            held = ([pil_to_pixels(frame, model.pixel_channels)
                     for frame in model.fit_references(images, (spec.width, spec.height))]
                    if passes and images else [])
            for passed in passes:
                progress("upscaling")
                x, params = run_pass(
                    model, x, cond, params, passed, stages=stages,
                    pixels=spec.delivered[0] * spec.delivered[1], token=token,
                    step_hook=stepping(token, progress, "sampling", done, total_steps),
                    frames=held)
                done += passed.refine.count if passed.refine is not None else 0
                token.check()

            x = model.finalize_latent(x, params)
            del cond_raw, latents, ref, held

            # Audio decoding is optional and gets its own residency stage.
            audio = None
            roles = model.audio_components()

            if roles:
                audio = stages.run(
                    model.decode_audio, x,
                    params,
                    resident=roles,
                    pixels=pixels,
                )
                token.check()

            stages.run(
                self._mux, x, spec, params, token, progress, output, audio,
                resident=("vae",),
                pixels=decoding,
            )
            plan = model.carry_plan()
            if spec.chain_role in ("first", "mid") and plan is not None:
                # The hand-off outlives the clip: every later link agrees with this
                # canvas through it. Beside the clip it describes.
                variant = getattr(model, "variant", None)
                # The keystone rides onward untouched: a carry hands the parent's
                # anchor down; a first link's is the picture's own latent frame.
                anchor = (spec.carry.anchor if spec.carry is not None
                          else model.chain_anchor())
                # A paired model hands the sound over beside the picture; the
                # window the next link hears is cut from it there.
                clip, sound = model.chain_streams(x)
                chain_path(output).write_bytes(
                    dump_chain(ChainState(
                        latents=clip.detach().float().cpu(),
                        anchor=None if anchor is None
                        else anchor.detach().float().cpu(),
                        audio=None if sound is None
                        else sound.detach().float().cpu(),
                        model=model.name,
                        variant=variant.name if variant is not None else None,
                        width=params.width, height=params.height,
                        frames=params.frames, fps=spec.fps,
                        seed=spec.seed, prompt=spec.prompt,
                        role=spec.chain_role, tail_drop=plan.tail_drop)))
            del x, audio

        logger.info("Video saved: %s", output)

    def _encode_references(self, images: list[Image.Image],
                           guides: list[ReferenceMedia],
                           spec: ResolvedVideo) -> tuple[list[torch.Tensor],
                                                         list[Condition]]:
        """The clip's frames and its reference conditions, fitted and put through the codec.

        Kept apart on the way out because the packing records which pinned row is which,
        and a reference is fitted by a different rule than a keyframe on purpose. Each
        keeps the frame it was anchored at, or none at all.

        Each reference is fitted on its own: two of them need not share a shape, since
        neither is cropped and each keeps a grid of its own in the trunk. Its frames are
        fitted alike and handed over together, so a codec that runs a clip causally sees
        the clip it is conditioning on.
        """
        model = self.model

        def encoded(pictures, fit):
            return model.encode_references(
                [pil_to_pixels(f, model.pixel_channels)
                 for f in fit(pictures, (spec.width, spec.height))],
                frames=spec.frame_count)

        conditions = []
        for index, (media, guide) in enumerate(zip(guides, spec.references), 1):
            fitted = media.frames
            picture = None
            if fitted:
                # Frames along one axis: what a codec takes together is one latent.
                pixels = [pil_to_pixels(image, model.pixel_channels) for image in fitted]
                one = pixels[0] if len(pixels) == 1 else torch.stack(pixels, dim=1)
                picture = model.encode_references([one], frames=spec.frame_count)[0]
            sound = (model.encode_sound(media.pcm, media.sample_rate)
                     if media.pcm is not None else None)
            if picture is None and sound is None:
                raise ValueError(f"reference {index} is neither a picture, a clip nor a sound")
            conditions.append(Condition(video=picture, audio=sound, frame=guide.frame))
        return (encoded(images, model.fit_references) if images else [], conditions)

    def _open_span(self, spec: ResolvedVideo, segment, cond):
        """What a span leaves in the run besides its latent: adapters, geometry, text.

        Ordered, because a model that splits its experts projects the conditioning with
        the one it is about to step.
        """
        self.model.switch_loras(spec.lora_specs.get(segment.stage),
                                segment.module, segment.stage)
        self.model.begin_segment(segment)
        return self.model.fuse_text(cond)

    def _denoise(self, x, segment, cond, params, token: Cancellation, progress,
                 done: int, total: int, transition=None):
        return walk(self.model, x, segment.steps, cond, segment.guidance_scale,
                   params.seed, sampler=params.sampler,
                   step_callback=stepping(token, progress, "sampling", done, total),
                   transition=transition)

    def _mux(self, latents, spec: ResolvedVideo, params: VideoSamplingParams,
             token: Cancellation, progress, output: Path, audio=None) -> None:
        """Decode into the container: the clip never exists all at once.

        Stays inside the ``vae`` stage because the generator pulls from the codec as the
        encoder drains it — which is also what lets one frame, rather than the clip, size
        the stage's headroom. The call itself is made inside, not beside the latents,
        because ``stages.run`` replays its callable on a retry and a generator started
        once would come back half-drained.
        """
        head_px = 0
        if spec.carry is not None and spec.carry_head:
            head_px = self.model.carry_plan().head_pixels(spec.carry_head)
        # A link that hands the chain on delivers none of its tail: whatever
        # follows continues from before the wind-down, and `last` — which nothing
        # follows — keeps every frame it sampled.
        plan = self.model.carry_plan()
        tail_px = (plan.tail_drop if plan is not None
                   and spec.chain_role in ("first", "mid") else 0)
        if head_px or tail_px:
            # The file holds the delivered clip: its length is what the container
            # times to, and what the audio is padded and trimmed to.
            spec = dataclasses.replace(
                spec, frame_count=spec.frame_count - head_px - tail_px)
        total = spec.frame_count

        def frames():
            progress("decoding", 0, total)
            with tqdm(total=total, desc="decoding") as bar:
                decoded = self.model.decode_frames(latents, params)
                # The carried head decodes — the codec is causal, and the delivered
                # frames are warm because of it — and is then not delivered.
                for _ in range(head_px):
                    token.check()
                    next(decoded)
                for i, frame in enumerate(islice(decoded, total)):
                    token.check()
                    progress("decoding", i + 1, total)
                    bar.update(1)
                    # uint8 is a finer step than a BF16 mantissa.
                    yield pixels_to_pil(frame)

        if audio is not None and (head_px or tail_px):
            # Both streams lose the head at the join and the tail behind it;
            # where the exact frame is, is the codec's grid's business and each
            # model trims it there.
            samples = audio.samples
            if head_px:
                samples = samples[:, round(head_px * audio.sample_rate / spec.fps):]
            if tail_px:
                samples = samples[:, :samples.shape[1]
                                  - round(tail_px * audio.sample_rate / spec.fps)]
            audio = Waveform(samples=samples, sample_rate=audio.sample_rate)

        progress("encoding", 0, total)
        record = {"model": self.model.name,
                  "prompt": spec.prompt,
                  "negative_prompt": spec.negative_prompt,
                  **spec.public()}
        if audio is None:
            encode_video(frames(), spec, token, output, progress, metadata=record)
        else:
            encode_video(frames(), spec, token, output, progress,
                         audio=audio.samples, sample_rate=audio.sample_rate,
                         metadata=record)


__all__ = ["VideoPipelineController"]
