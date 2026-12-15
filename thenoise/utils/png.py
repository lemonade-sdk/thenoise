"""Image output: containers, and the provenance metadata that survives them.

Controllers attach a :class:`PngInfo` to their result as the container-independent
record of text chunks; the writers here render it into the container being written
-- tEXt chunks in PNG, one XMP packet in the lossy containers. A1111 compatibility
is a PNG affordance: webp and avif carry the machine-readable chunks, not the text.
"""
from __future__ import annotations

import io
import json
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional
from xml.etree import ElementTree
from xml.sax.saxutils import escape

from PIL.PngImagePlugin import PngInfo, iTXt

from thenoise.postprocess.options import PostprocessOptions
from thenoise.utils.options import option_values

if TYPE_CHECKING:  # pragma: no cover - only for annotations
    from thenoise.upscale import UpscalePlan

#: The containers an image can be written in, and the kwargs each encoder is asked
#: with. PNG is the lossless default; webp and avif are lossy. ``exact`` keeps webp
#: from premultiplying alpha, which a matte cannot survive.
IMAGE_ENCODERS = {
    "png": {},
    "webp": {"quality": 85, "exact": True},
    "avif": {"quality": 60},
}

DEFAULT_IMAGE_FORMAT = "png"

#: What each container answers with on the wire.
IMAGE_MEDIA_TYPES = {"png": "image/png", "webp": "image/webp", "avif": "image/avif"}

#: Side limits of the lossy formats, above which the encoder would fail opaquely.
_IMAGE_MAX_SIDE = {"webp": 16383, "avif": 65536}

XMP_NAMESPACE = "urn:thenoise:1.0"


def _xmp_packet(chunks) -> bytes:
    body = escape(json.dumps({key: str(value) for key, value in chunks.items()}))
    return (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        f'<tn:chunks xmlns:tn="{XMP_NAMESPACE}">{body}</tn:chunks>'
        '</x:xmpmeta><?xpacket end="w"?>'
    ).encode("utf-8")


def _read_xmp(blob) -> dict:
    """The chunks an XMP packet of ours carries; ``{}`` for anything else. A
    third-party packet must not be the reason a file refuses to open."""
    try:
        root = ElementTree.fromstring(blob)
        for node in root.iter(f"{{{XMP_NAMESPACE}}}chunks"):
            loaded = json.loads(node.text)
            if isinstance(loaded, dict):
                return loaded
    except Exception:
        return {}
    return {}


def text_chunks(image) -> dict:
    """The provenance chunks of an image, whichever container it was read from.

    PNG keeps each chunk on ``info`` under its own key; webp and avif carry the whole
    set in one XMP packet, which answers wherever both are present.
    """
    info = getattr(image, "info", {})
    chunks = {key: value for key, value in info.items()
              if isinstance(key, str) and (isinstance(value, str)
                                           or isinstance(value, iTXt))}
    xmp = info.get("xmp")
    if xmp:
        chunks.update(_read_xmp(xmp))
    return chunks


def _provenance(image, keyword: str, data: dict) -> PngInfo:
    """A :class:`PngInfo` of ``image``'s own chunks plus ``data`` under ``keyword``.
    The chunk about to be written is dropped, so repeated operations replace it.
    """
    chunks = text_chunks(image)
    chunks.pop(keyword, None)
    pnginfo = PngInfo()
    for key, value in chunks.items():
        pnginfo.add_text(key, value)
    pnginfo.add_text(keyword, json.dumps(data))
    return pnginfo


def build_pnginfo(
    *,
    model: str,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    guidance_scale: float,
    seed: int,
    upscale: UpscalePlan,
    sampler: str,
    postprocess: PostprocessOptions,
    lora_specs: Optional[List[str]],
    sigmas: Optional[List[float]] = None,
    flow_shift: Optional[float] = None,
    ref_method: Optional[str] = None,
    kv_cache: Optional[bool] = None,
    source: Optional["PIL.Image.Image"] = None,
) -> PngInfo:
    """A ``generation_data`` JSON chunk of every resolved parameter, plus a
    human-readable ``parameters`` chunk (A1111-compatible: prompt lines then pairs).
    """
    record = {
        "model": model,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "seed": seed,
        "upscale": upscale.describe(),
        "sampler": sampler,
        # Every post-decode knob, flat and by its declared name.
        **option_values(postprocess),
        "lora_specs": lora_specs,
        "sigmas": sigmas,
        # Both answers to what ladder, since a grid says nothing about the other one.
        "flow_shift": flow_shift,
        "ref_method": ref_method,
        "kv_cache": kv_cache,
    }
    if source is not None:
        return _provenance(source, "edit_data", record)

    pnginfo = PngInfo()
    pnginfo.add_text("generation_data", json.dumps(record))

    # Human-readable "parameters" text (A1111-compatible): prompt lines, optional
    # "Negative prompt: " line, then one line of comma-separated "Key: value" pairs.
    parts: list[str] = [prompt]
    if negative_prompt:
        parts.append(f"Negative prompt: {negative_prompt}")

    meta_parts = [
        f"Model: {model}",
        f"Steps: {steps}",
        f"Sampler: {sampler}",
        f"Cfg scale: {guidance_scale}",
        f"Seed: {seed}",
    ]
    if upscale.upscaled:
        meta_parts.append("Upscale: "
                          + ", ".join(f"{p.name} {p.scale}x" for p in upscale.passes))
        meta_parts.append("Delivered: {}x{}".format(*upscale.delivered))
    if lora_specs:
        meta_parts.append(f"LoRA: {'; '.join(lora_specs)}")
    if sigmas:
        meta_parts.append(f"Sigmas: {'/'.join(f'{s:g}' for s in sigmas)}")
    if flow_shift is not None:
        meta_parts.append(f"Flow shift: {flow_shift:g}")
    parts.append(", ".join(meta_parts))
    pnginfo.add_text("parameters", "\n".join(parts))

    return pnginfo


def pnginfo_of(image) -> Optional[PngInfo]:
    """The provenance a controller attached to ``image``, or ``None`` if it attached none."""
    return getattr(image, "_pnginfo", None)


def _check_lossy_fit(image, output_format: str) -> None:
    if image.mode not in ("L", "RGB", "RGBA"):
        raise ValueError(
            f"{output_format} carries L, RGB and RGBA images; a {image.mode} "
            f"image needs {DEFAULT_IMAGE_FORMAT}")
    limit = _IMAGE_MAX_SIDE[output_format]
    if max(image.size) > limit:
        raise ValueError(f"{output_format} images are limited to {limit} pixels a side")


def _pnginfo_chunks(pnginfo) -> dict:
    """The text chunks a :class:`PngInfo` carries, as a dict.

    Pillow keeps a PngInfo as encoded ``(cid, data, after_idat)`` tuples; only the
    text chunks travel to the lossy containers, and anything else a caller stuffed
    in with ``add()`` is dropped rather than guessed at.
    """
    out = {}
    for cid, data, *_ in pnginfo.chunks:
        try:
            if cid == b"tEXt":
                key, value = data.split(b"\0", 1)
                out[key.decode("latin-1")] = value.decode("latin-1")
            elif cid == b"zTXt":
                key, _method, blob = data.split(b"\0", 2)
                out[key.decode("latin-1")] = zlib.decompress(blob).decode("latin-1")
            elif cid == b"iTXt":
                # keyword, compression flag, compression method, language, translated
                # keyword, text -- add_itxt uses no compression, and the flags are
                # single bytes, so the text is what remains.
                key, _flag, _method, _lang, _desc, text = data.split(b"\0", 5)
                out[key.decode("utf-8")] = text.decode("utf-8")
        except Exception:
            continue
    return out


def _save_kwargs(image, output_format: str, explicit_format: bool) -> dict:
    """What ``image.save`` is asked with for ``output_format``.

    ``explicit_format`` names the format even to a path, which a file name already
    says through its extension; a buffer has no extension and needs the naming.
    """
    try:
        options = IMAGE_ENCODERS[output_format]
    except KeyError:
        raise ValueError(f"no image writer for {output_format!r}") from None
    if output_format == DEFAULT_IMAGE_FORMAT:
        kwargs = {"format": "PNG"} if explicit_format else {}
        kwargs["pnginfo"] = pnginfo_of(image)
        return kwargs
    _check_lossy_fit(image, output_format)
    kwargs = {"format": output_format.upper(), **options}
    pnginfo = pnginfo_of(image)
    if pnginfo is not None:
        kwargs["xmp"] = _xmp_packet(_pnginfo_chunks(pnginfo))
    return kwargs


def encode_image(image, output_format: str = DEFAULT_IMAGE_FORMAT) -> bytes:
    """The bytes of ``image`` in ``output_format``, carrying the provenance the
    controller attached: tEXt chunks in PNG, the same chunk set as XMP elsewhere.
    """
    content = io.BytesIO()
    image.save(content, **_save_kwargs(image, output_format, explicit_format=True))
    return content.getvalue()


def save_output(image, path: str, output_format: Optional[str] = None) -> str:
    """Write a controller's image, keeping the chunks it attached.

    The container is the one asked for, or the one the name's extension promises,
    or PNG; a name promising another container is refused rather than renamed.
    A name with no extension gains the container's own, and the path written
    comes back for the caller to log.
    """
    name = Path(path)
    suffix = name.suffix[1:].lower()
    if output_format:
        if suffix and suffix != output_format:
            raise ValueError(f"output {name} ends in .{suffix}, not .{output_format}")
    else:
        output_format = suffix if suffix in IMAGE_ENCODERS else DEFAULT_IMAGE_FORMAT
    if not suffix:
        name = name.with_name(f"{name.name}.{output_format}")
    image.save(str(name), **_save_kwargs(image, output_format, explicit_format=False))
    return str(name)


def build_upscale_pnginfo(
    image: "PIL.Image.Image",
    upscaler_model: str,
    upscale_factor: float,
) -> PngInfo:
    """The source image's chunks plus this upscale's ``upscale_data`` record."""
    return _provenance(image, "upscale_data", {
        "upscaler_model": upscaler_model,
        "upscale_factor": upscale_factor,
    })


def build_controlmap_pnginfo(
    source: "PIL.Image.Image",
    control_type: str,
    model: str,
    options: dict,
) -> PngInfo:
    """The source's chunks plus this extraction's ``controlmap_data`` record. The map
    is its input's size, so the PNG header already states the geometry.
    """
    return _provenance(source, "controlmap_data", {
        "type": control_type,
        "model": model,
        "options": options,
    })
