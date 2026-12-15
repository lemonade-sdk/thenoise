"""Video container encoding via PyAV.

Frames are fed individually; no giant RGBA video array is allocated by the muxer.
The output becomes visible only after close/trailer and an atomic rename.
"""
from __future__ import annotations

import json
import os
from fractions import Fraction
from pathlib import Path
from typing import Iterable

import av
import numpy as np

from thenoise.jobs import Cancellation
from thenoise.utils.media import pcm_array, pcm_resample
from .spec import ResolvedVideo

#: The audio codec each container carries, the rate its encoder is opened at, and the
#: frame length that encoder consumes. Opus opens only at 8, 12, 16, 24 or 48 kHz and eats
#: 20 ms at a time, so WebM encodes at 48 kHz whatever rate the model's codec answered
#: (H3's is 32 kHz) and the samples are moved there first; AAC and FLAC take the rate they
#: are handed and frame themselves at 1024 samples, FLAC mastering the float to 16 bit.
AUDIO_CODECS = {"mp4": ("aac", None, 1024), "webm": ("libopus", 48000, 960),
                "mkv": ("flac", None, 1024)}

#: Container -> video codec, pixel format and encoder options. mp4 and webm are written
#: for watching; mkv is the master copy: FFV1, bit-exact from the delivered pixels, for
#: re-encoding and editing pipelines. FFV1 takes bgr0 because some libav builds have no
#: 8-bit gbrp in their FFV1 encoder, and bgr0 repacks RGB24 bit for bit. vp9's cpu-used
#: stays at or below 4: above it libvpx leaves the deadline mode where crf rate control
#: lives.
VIDEO_ENCODERS = {
    "mp4": ("libx264", "yuv420p", {"crf": "23"}),
    "webm": ("libvpx-vp9", "yuv420p", {"cpu-used": "4", "row-mt": "1", "crf": "32"}),
    "mkv": ("ffv1", "bgr0", {}),
}

#: The registered muxer name where it differs from the file suffix.
CONTAINER_NAMES = {"mkv": "matroska"}

#: Muxer options the containers need for what we write: an mp4 keeps arbitrary
#: metadata keys only when the mov muxer is told to use keyed tags.
CONTAINER_OPTIONS = {"mp4": {"movflags": "use_metadata_tags"}}


def _prepare_audio(audio, sample_rate):
    if not isinstance(sample_rate, int) or not 8000 <= sample_rate <= 192000:
        raise ValueError("audio sample rate must be between 8000 and 192000 Hz")
    return pcm_array(audio)


def encode_video(frames: Iterable, spec: ResolvedVideo, token: Cancellation, out: Path,
                 progress, *, audio=None, sample_rate: int | None = None,
                 metadata=None) -> None:
    """Decode into the container: the clip never exists all at once.

    ``metadata`` is the resolved generation record, written whole under
    ``generation_data``, the key the images use. Matroska uppercases tag keys on
    the way back out; mp4 and webm give them as written.
    """
    samples = _prepare_audio(audio, sample_rate) if audio is not None else None
    audio_codec, audio_rate, audio_frame = AUDIO_CODECS[spec.output_format]
    layout = ""
    if samples is not None:
        layout = "mono" if samples.shape[0] == 1 else "stereo"
        if audio_rate and sample_rate != audio_rate:
            samples = pcm_resample(samples, sample_rate, audio_rate, layout)
            sample_rate = audio_rate
        # Pad/trim the generated audio to the requested video timeline.
        wanted = round(spec.frame_count * sample_rate / spec.fps)
        if samples.shape[1] < wanted:
            samples = np.pad(samples, ((0, 0), (0, wanted - samples.shape[1])))
        else:
            samples = np.ascontiguousarray(samples[:, :wanted])
    codec, pix_fmt, options = VIDEO_ENCODERS[spec.output_format]
    muxer = CONTAINER_NAMES.get(spec.output_format, spec.output_format)
    tmp = out.with_name(out.name + ".part")
    frame_count = 0
    try:
        with av.open(str(tmp), mode="w", format=muxer,
                     options=CONTAINER_OPTIONS.get(spec.output_format)) as container:
            if metadata is not None:
                container.metadata["generation_data"] = json.dumps(metadata)
            stream = container.add_stream(codec, rate=spec.fps)
            # The canvas the file holds, not the one the DiT sampled.
            stream.width, stream.height = spec.delivered
            stream.pix_fmt = pix_fmt
            if options:
                stream.options = dict(options)
            audio_stream = None
            audio_pos = 0
            if samples is not None:
                audio_stream = container.add_stream(audio_codec, rate=sample_rate)
                audio_stream.layout = layout
                audio_timebase = Fraction(1, sample_rate)

            def encode_audio_until(limit):
                nonlocal audio_pos
                if audio_stream is None:
                    return
                limit = min(limit, samples.shape[1])
                while audio_pos < limit:
                    token.check()
                    remaining = samples.shape[1] - audio_pos
                    if remaining < audio_frame:
                        chunk = np.zeros((samples.shape[0], audio_frame), dtype=np.float32)
                        chunk[:, :remaining] = samples[:, audio_pos:]
                        count = remaining
                    elif limit - audio_pos >= audio_frame:
                        chunk = np.ascontiguousarray(samples[:, audio_pos:audio_pos + audio_frame])
                        count = audio_frame
                    else:
                        break
                    aframe = av.AudioFrame.from_ndarray(chunk, format="fltp", layout=layout)
                    aframe.sample_rate = sample_rate
                    aframe.time_base = audio_timebase
                    aframe.pts = audio_pos
                    for packet in audio_stream.encode(aframe):
                        container.mux(packet)
                    audio_pos += count

            for frame in frames:
                token.check()
                if hasattr(frame, "convert"):
                    frame = np.asarray(frame.convert("RGB"))
                else:
                    frame = np.asarray(frame)
                if frame.shape != (*reversed(spec.delivered), 3):
                    raise ValueError(f"decoded video frame has unexpected shape {frame.shape}")
                av_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
                for packet in stream.encode(av_frame):
                    container.mux(packet)
                frame_count += 1
                if audio_stream is not None:
                    encode_audio_until(round(frame_count * sample_rate / spec.fps))
                progress("encoding", frame_count, spec.frame_count)
            if frame_count != spec.frame_count:
                raise ValueError(f"decoder yielded {frame_count} frames, expected {spec.frame_count}")
            token.check()
            for packet in stream.encode():
                container.mux(packet)
            if audio_stream is not None:
                encode_audio_until(samples.shape[1])
                for packet in audio_stream.encode():
                    container.mux(packet)
        token.check()
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
