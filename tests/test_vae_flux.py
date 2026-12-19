"""The Flux VAE (used by Z-Image, and the latent format of the Flux upscaler).

The 8x decode and encode geometry, the latent normalization and the checkpoint
loader's key handling, on a reduced-channel instance.
"""
from __future__ import annotations

import pytest
import torch

from conftest import write_safetensors
from thenoise.vae import AutoencoderKLFlux, load_flux_vae


def _tiny_vae() -> AutoencoderKLFlux:
    """The shipped architecture with 8-channel blocks (weights are random)."""
    return AutoencoderKLFlux(
        block_out_channels=(8, 8, 8, 8), norm_num_groups=4, layers_per_block=0
    )


@pytest.fixture(scope="module")
def tiny_vae():
    return _tiny_vae().eval().requires_grad_(False)


def test_decode_upsamples_the_latent_8x_and_clamps(tiny_vae):
    with torch.no_grad():
        pixels = tiny_vae.decode_to_pixels(torch.randn(1, 16, 4, 4))
    assert pixels.shape == (1, 3, 32, 32)  # 8x spatial compression
    assert pixels.dtype == torch.float32
    assert pixels.min() >= -1.0 and pixels.max() <= 1.0


def test_decode_accepts_odd_latent_sizes(tiny_vae):
    with torch.no_grad():
        pixels = tiny_vae.decode_to_pixels(torch.randn(1, 16, 3, 5))
    assert pixels.shape == (1, 3, 24, 40)


def test_decode_applies_the_affine_latent_transform(tiny_vae, monkeypatch):
    """``decode_to_pixels`` undoes ``(raw - shift) * scale`` before the decoder — the
    exact inverse of the Flux latent-format adaptor used by the Sesqui upscale path.

    The constants are the ones shipped in the checkpoint (transcribed here).
    """
    assert AutoencoderKLFlux.z_dim == 16
    assert AutoencoderKLFlux.scaling_factor == pytest.approx(0.3611)
    assert AutoencoderKLFlux.shift_factor == pytest.approx(0.1159)
    seen = {}

    def spy_decode(z):
        seen["z"] = z.clone()
        return torch.zeros(1, 3, 8, 8)

    monkeypatch.setattr(tiny_vae, "decode", spy_decode)
    latents = torch.full((1, 16, 1, 1), 0.5)
    tiny_vae.decode_to_pixels(latents)

    expected = 0.5 / AutoencoderKLFlux.scaling_factor + AutoencoderKLFlux.shift_factor
    assert torch.allclose(seen["z"].float(), torch.full_like(seen["z"], expected, dtype=torch.float32))


def test_encode_answers_the_mean_in_the_canonical_frame(tiny_vae):
    """``encode_pixels_to_latents`` states ``scale * (mean - shift)`` over the
    first half of ``conv_out``'s moments — and the affine cancels at the far
    end: handing that canonical to ``decode_to_pixels`` delivers exactly the
    mean onward to the decoder.
    """
    x = torch.zeros(1, 3, 32, 32)
    with torch.no_grad():
        moments = tiny_vae.encoder(x.to(dtype=tiny_vae.dtype))
        mean = moments[:, :16]
        canonical = tiny_vae.encode_pixels_to_latents(x)
        assert canonical.dtype == torch.float32
        assert torch.allclose(
            canonical,
            (mean.float() - AutoencoderKLFlux.shift_factor)
            * AutoencoderKLFlux.scaling_factor,
        )
        through = tiny_vae.decode_to_pixels(canonical)
        direct = tiny_vae.decode(mean).clamp(-1, 1)
    assert torch.allclose(through, direct, atol=1e-5)


def test_encode_downsamples_the_image_8x(tiny_vae):
    with torch.no_grad():
        latent = tiny_vae.encode_pixels_to_latents(torch.zeros(1, 3, 40, 24))
    assert latent.shape == (1, 16, 5, 3)


def test_dtype_and_device_follow_the_weights(tiny_vae):
    assert tiny_vae.dtype == tiny_vae.conv_in.weight.dtype
    assert tiny_vae.device == tiny_vae.conv_in.weight.device


def _write_ae_checkpoint(tmp_path, vae):
    """Write a checkpoint in the shipped ``ae.safetensors`` key layout: the decoder
    side under ``decoder.``, the encoder's under ``encoder.``, and nothing else —
    the released AE is exactly those two halves.
    """
    from safetensors.torch import save_file

    tensors = {f"decoder.{k}": v for k, v in vae.state_dict().items()
               if not k.startswith("encoder.")}
    tensors |= {k: v for k, v in vae.state_dict().items() if k.startswith("encoder.")}
    save_file(tensors, str(tmp_path / "ae.safetensors"))
    return str(tmp_path / "ae.safetensors")


def test_load_flux_vae_reads_both_halves(tmp_path, monkeypatch):
    source = _tiny_vae()
    path = _write_ae_checkpoint(tmp_path, source)

    monkeypatch.setattr("thenoise.vae.flux.AutoencoderKLFlux", _tiny_vae)
    vae = load_flux_vae(path, device="cpu", dtype=torch.bfloat16)

    assert isinstance(vae, AutoencoderKLFlux)
    assert vae.dtype == torch.bfloat16
    # freezing is the registry's job, not the loader's (see tests/test_memory.py)
    reference = source.state_dict()
    assert set(vae.state_dict()) == set(reference)
    for key, value in vae.state_dict().items():
        assert torch.allclose(value.float(), reference[key].float(), atol=1e-2), key


def test_the_flux_ae_picks_its_own_compute_dtype(tmp_path, monkeypatch):
    """``dtype`` is an override; leaving it out is not a request for FP32."""
    path = _write_ae_checkpoint(tmp_path, _tiny_vae())
    monkeypatch.setattr("thenoise.vae.flux.AutoencoderKLFlux", _tiny_vae)

    assert load_flux_vae(path, device="cpu").dtype is AutoencoderKLFlux.compute_dtype
    assert load_flux_vae(path, device="cpu", dtype=torch.float32).dtype is torch.float32


def test_load_flux_vae_rejects_a_file_without_decoder_keys(tmp_path, monkeypatch):
    path = write_safetensors(tmp_path / "wrong.safetensors", {"unet.weight": torch.zeros(1)})
    monkeypatch.setattr("thenoise.vae.flux.AutoencoderKLFlux", _tiny_vae)
    with pytest.raises(ValueError, match="does not match the Flux AE signature"):
        load_flux_vae(path, device="cpu")
