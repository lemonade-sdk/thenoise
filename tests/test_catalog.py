"""The model catalog's shared contract: defaults, geometry and latent upscalers.

One table-driven test per contract, over every registered adapter, so a new model
is covered by being added to ``MODEL_CATALOG`` rather than by writing yet another
per-model test file.
"""
from __future__ import annotations

import pytest
import torch

from conftest import CATALOG_IDS, IMAGE_CATALOG, IMAGE_CATALOG_IDS, MODEL_CATALOG
from thenoise.mediums import MEDIUMS, controller_for
from thenoise.mesh.options import options_for
from thenoise.mesh.spec import MeshSpec
from thenoise.models.base import DiffusionModel
from thenoise.models.mesh_base import MeshModel
from thenoise.samplers import create_sampler
from thenoise.upscale import (
    SesquiLSRUpscaler,
    _UPSCALER_FORMATS,
)


@pytest.mark.parametrize("model", MODEL_CATALOG, ids=CATALOG_IDS)
def test_model_defaults_are_a_usable_superset_of_the_base(model):
    """A merge that drops a base preference KeyErrors at request time."""
    assert set(DiffusionModel.DEFAULT_PREFS) <= set(model.DEFAULT_PREFS)


SHAPES = [cls for cls in MODEL_CATALOG if issubclass(cls, MeshModel)]


@pytest.mark.parametrize("model", SHAPES, ids=[cls.name for cls in SHAPES])
def test_a_shape_model_answers_every_option_it_declares(model):
    """An option the preferences do not carry is a refusal on somebody's request, halfway
    into a job, rather than a bug caught when the model was added."""
    assert options_for(MeshSpec(image=b"x"), model.MESH_OPTIONS, model.DEFAULT_PREFS)


def test_every_catalog_medium_is_served():
    """An adapter naming a medium with no registry entry would fail at serve time."""
    for cls in MODEL_CATALOG:
        assert cls.MEDIUM in MEDIUMS, f"{cls.name} declares medium {cls.MEDIUM!r}"


def test_the_engine_contract_asks_for_nothing_that_draws_pixels():
    """A VAE, a latent upscaler and a size grid belong to ``PixelModel``, not the engine."""
    # `detect` is not among these: a model states its claim in `SIGNATURE`, and only
    # writes the method when the claim is not a plain name test.
    assert DiffusionModel.__abstractmethods__ == frozenset(
        {"encode_prompt", "init_latents", "schedule", "denoise_step"})


def test_an_unregistered_medium_is_refused_by_name():
    """The message a medium gets before its registry entry exists."""
    class Unregistered:
        MEDIUM = "sculpture"

    with pytest.raises(ValueError, match="no medium 'sculpture' is registered"):
        controller_for(Unregistered(), pixel_upscalers=None)


@pytest.mark.parametrize("model", IMAGE_CATALOG, ids=IMAGE_CATALOG_IDS)
def test_an_image_default_sampler_names_a_registered_solver(model):
    """A typo'd sampler name only blows up when somebody generates: tie it to the
    machinery. Video is not here because its recipe is per variant, layered over the
    class defaults at resolve time; ``test_video_shared.py`` ties that layer to the
    registry instead.
    """
    create_sampler(model.DEFAULT_PREFS["sampler"], model)


@pytest.mark.parametrize("model", IMAGE_CATALOG, ids=IMAGE_CATALOG_IDS)
def test_every_image_adapter_declares_its_latent_pass(model):
    """Declared on the adapter, not inherited from a model that has no pass. That the
    strategy exists and keeps the scale it advertises is checked when the class body
    runs, which is earlier than any test can be.
    """
    assert "LATENT_UPSCALE" in vars(model)
    assert model.LATENT_UPSCALE.resolved_scale > 1


@pytest.fixture(scope="module")
def latent_upscalers():
    """Each registered latent format loaded once (a few MB of committed weights)."""
    return {
        fmt: SesquiLSRUpscaler(fmt, device="cpu", dtype=torch.bfloat16)
        for fmt in _UPSCALER_FORMATS
    }


@pytest.mark.parametrize("fmt", sorted(_UPSCALER_FORMATS))
def test_latent_upscaler_matches_its_format_registry(fmt, latent_upscalers):
    """Registry channels agree with the shipped weights, and the round trip works.

    ``SesquiLSRUpscaler`` converts the canonical latent to raw VAE space, upscales and
    converts back: ``to_vae_latent`` must land on the registry's raw channel count and
    one call must hand back a canonical latent at the requested factor.
    """
    upscaler = latent_upscalers[fmt]
    _factory, filename, channels = _UPSCALER_FORMATS[fmt]
    adaptor = upscaler.adaptor

    z = torch.randn(1, adaptor.external_channels, 4, 4)
    assert adaptor.to_vae_latent(z).to(torch.bfloat16).shape[1] == channels, \
        f"{fmt} ({filename}) carries the wrong raw channel count"

    z_up = upscaler(z)
    assert z_up.shape == (
        1,
        adaptor.external_channels,
        upscaler.scale * 4,
        upscaler.scale * 4,
    )

    # An identity-size pass through the adaptor pair must be lossless.
    identity = adaptor.from_vae_latent(adaptor.to_vae_latent(z).float())
    assert torch.allclose(identity, z, atol=1e-4)
