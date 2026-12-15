"""The containers an image can be written in, and the provenance that survives them."""
import io
import json

import numpy as np
import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from thenoise.utils.png import (
    DEFAULT_IMAGE_FORMAT,
    IMAGE_ENCODERS,
    build_upscale_pnginfo,
    encode_image,
    save_output,
    text_chunks,
)


def _fox():
    image = Image.fromarray(
        np.random.default_rng(3).integers(0, 256, size=(48, 64, 3), dtype=np.uint8),
        "RGB")
    chunks = {"generation_data": json.dumps({"seed": 42, "prompt": "a fox"}),
              "parameters": "a fox\nSeed: 42",
              "a1111_foreign": "kept"}
    pnginfo = PngInfo()
    for key, value in chunks.items():
        pnginfo.add_text(key, value)
    image._pnginfo = pnginfo
    return image, chunks


@pytest.mark.parametrize("fmt", IMAGE_ENCODERS)
def test_every_container_carries_the_chunks_back(fmt):
    image, chunks = _fox()
    back = Image.open(io.BytesIO(encode_image(image, fmt)))
    assert {k: str(v) for k, v in text_chunks(back).items()} == chunks


@pytest.mark.parametrize("fmt", ["webp", "avif"])
def test_the_lossy_formats_take_the_chunks_as_one_xmp_packet(fmt):
    image, _ = _fox()
    back = Image.open(io.BytesIO(encode_image(image, fmt)))
    assert back.info.get("xmp"), fmt
    assert b"urn:thenoise:1.0" in back.info["xmp"]


def test_a_provenance_chain_survives_crossing_containers(tmp_path):
    image, chunks = _fox()
    edited = Image.open(save_output(image, f"{tmp_path}/clip.avif"))
    edited._pnginfo = build_upscale_pnginfo(edited, "esrgan-x4", 2.0)
    final = save_output(edited, f"{tmp_path}/up.webp")
    kept = text_chunks(Image.open(final))
    assert json.loads(kept["generation_data"]) == json.loads(chunks["generation_data"])
    assert json.loads(kept["upscale_data"])["upscaler_model"] == "esrgan-x4"


def test_the_container_is_the_flag_the_extension_or_the_default(tmp_path):
    image, _ = _fox()
    assert save_output(image, f"{tmp_path}/bare").endswith(
        f".{DEFAULT_IMAGE_FORMAT}")
    assert save_output(image, f"{tmp_path}/shot.webp").endswith(".webp")
    assert save_output(image, f"{tmp_path}/shot", "avif").endswith(".avif")


def test_a_name_promising_one_container_is_not_renamed_into_another(tmp_path):
    image, _ = _fox()
    with pytest.raises(ValueError, match="ends in .png, not .webp"):
        save_output(image, f"{tmp_path}/x.png", "webp")


def test_a_mode_a_lossy_container_cannot_hold_is_refused_not_downgraded():
    with pytest.raises(ValueError, match=f"needs {DEFAULT_IMAGE_FORMAT}"):
        encode_image(Image.new("CMYK", (8, 8)), "webp")


def test_an_image_without_attached_provenance_writes_no_packet():
    data = encode_image(Image.new("RGB", (8, 8)), "avif")
    assert b"thenoise" not in data
    assert text_chunks(Image.open(io.BytesIO(data))) == {}


def test_a_foreign_xmp_packet_is_not_mistaken_for_ours():
    image = Image.new("RGB", (8, 8))
    buf = io.BytesIO()
    image.save(buf, format="WEBP", xmp=b'<?xpacket begin="?><x:xmpmeta/>')
    assert text_chunks(Image.open(io.BytesIO(buf.getvalue()))) == {}
