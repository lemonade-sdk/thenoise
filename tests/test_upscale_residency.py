"""The weights a latent pass builds for itself, and what the memory manager is told
about them: registration at build time, the roles that let a stage hold them, and the
seam where the two are compared.
"""
from __future__ import annotations

import pytest

from conftest import StubModel, StubNetUpscaler
from thenoise.upscale import STRATEGIES, UPSCALER_ROLE, Strategy, UpscalerSpec


class _Weightless(StubNetUpscaler):
    """A transform that claims a role and builds no module for it."""

    def __init__(self, scale: int, nbytes: int = 4096):
        super().__init__(scale, nbytes)
        self.components = {}


def _model_with(monkeypatch, *, roles=(UPSCALER_ROLE,), build=StubNetUpscaler):
    """A stub adapter whose declared pass builds weights."""
    monkeypatch.setitem(
        STRATEGIES, "test:weights",
        Strategy(2, lambda model, spec: build(spec.resolved_scale), roles=roles))
    model = StubModel()
    model.LATENT_UPSCALE = UpscalerSpec("test:weights")
    return model


def test_the_net_a_pass_builds_is_registered_under_its_role(monkeypatch):
    model = _model_with(monkeypatch)

    built = model.get_upscaler()

    assert model.memory.component_names() == {UPSCALER_ROLE}
    assert model.memory.component(UPSCALER_ROLE) is built.net
    assert model.memory.weight_bytes(UPSCALER_ROLE) == 4096


def test_the_transform_is_built_and_registered_once(monkeypatch):
    model = _model_with(monkeypatch)

    first = model.get_upscaler()
    assert model.get_upscaler() is first
    assert model.memory.component_names() == {UPSCALER_ROLE}


def test_the_stage_that_names_the_role_places_it(monkeypatch):
    model = _model_with(monkeypatch)
    net = model.get_upscaler().net
    assert net.moves == []  # meta is where it came up, so it is not resident

    with model.memory.stage(UPSCALER_ROLE, pixels=0):
        assert net.moves == ["cpu"]
    assert net.moves == ["cpu"]  # and nothing moved on the way out


def test_a_role_declared_but_never_built_is_refused(monkeypatch):
    """A stage would otherwise hold a name with nothing behind it."""
    model = _model_with(monkeypatch, build=_Weightless)

    with pytest.raises(ValueError, match=r"declares roles \['upscaler'\] and built \[\]"):
        model.get_upscaler()


def test_weights_built_but_never_declared_are_refused(monkeypatch):
    """The other half: registered, but held by no stage, so residency could evict the net
    between the two halves of one pass.
    """
    model = _model_with(monkeypatch, roles=())

    with pytest.raises(ValueError, match="declares roles \\[\\] and built \\['upscaler'\\]"):
        model.get_upscaler()
