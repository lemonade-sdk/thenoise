"""The shape medium's declaration: what a request may move, what a model may answer."""

import pytest
from pydantic import ValidationError

from thenoise.mesh.options import (CUT, PROMPT, SAMPLING, DEFAULT_MESH_SCALE, ShapeOptions,
                                   fields_of, in_stage)
from thenoise.mesh.spec import MeshSpec
from thenoise.models.hunyuan3d21 import Hunyuan3D21ShapeModel
from thenoise.utils.options import option_meta, option_names
from thenoise.utils.spec import prefer

ALL = option_names(ShapeOptions)


class Varies:
    """The two facts the lookup reads: a name to blame, and which fields it accepts."""

    def __init__(self, *fields, standards=None):
        self.name = "stub"
        self.MESH_FIELDS = tuple(dict.fromkeys(("scale", *fields)))
        self.standards = {"scale": DEFAULT_MESH_SCALE, "latents": 4096,
                          "octree_resolution": 384, "bounds": 1.01, "mc_level": 0.0,
                          **(standards or {})}


def lookup(*fields, asked=None, **standards):
    """What the lookup answers for a request, against a model with its own standards.

    ``pref`` is the real one, so a field the request left out is the model's to answer.
    """
    model = Varies(*fields)
    spec = MeshSpec(image=b"png") if asked is None else asked
    return fields_of(spec, model, prefer(spec, {**model.standards, **standards}))


def test_a_field_declares_which_part_of_a_run_it_belongs_to():
    """A field with no stage is keyed by no cache, so its number would be reused across a
    request that changed it. `scale` is applied to the written file, so it keys nothing."""
    assert in_stage(PROMPT) == ()
    assert in_stage(SAMPLING) == ("latents",)
    assert set(in_stage(CUT)) == {"octree_resolution", "bounds", "mc_level"}


@pytest.mark.parametrize("name", ALL)
def test_a_number_beyond_either_edge_is_refused_at_the_wire_naming_the_field(name):
    """One declaration of the edges behind the CLI flag, the wire field and the pane."""
    meta = option_meta(ShapeOptions, name)
    for bad in (meta["le"] + 1, meta["ge"] - 1):
        with pytest.raises(ValidationError) as caught:
            MeshSpec(image=b"png", **{name: bad})
        assert [one["loc"][0] for one in caught.value.errors()] == [name], (name, bad)


def test_a_shape_is_written_at_its_own_size_unless_asked_otherwise():
    assert lookup()["scale"] == DEFAULT_MESH_SCALE
    assert lookup(asked=MeshSpec(image=b"png", scale=100.0))["scale"] == 100.0


def test_only_the_fields_a_model_accepts_come_out_of_the_lookup():
    assert lookup("latents") == {"scale": DEFAULT_MESH_SCALE, "latents": 4096}
    assert set(lookup("latents", "bounds", "mc_level", "octree_resolution")) == set(ALL)


def test_a_field_the_loaded_model_does_not_accept_is_refused_by_name():
    """A number that changes nothing is a request nobody answered, so it is refused with the
    words the caller needs to fix it: the name asked for, and the names that mean anything."""
    model = Varies("octree_resolution")
    with pytest.raises(ValueError, match="accepts no latents") as caught:
        fields_of(MeshSpec(image=b"png", latents=1024), model,
                  prefer(MeshSpec(image=b"png"), model.standards))
    assert "it accepts scale, octree_resolution" in str(caught.value)


def test_a_model_cannot_accept_a_field_the_medium_never_declared():
    """A field nobody declared has no bounds, no flag and no wire field to arrive on."""
    model = Varies("grain")
    with pytest.raises(ValueError, match=r"accepts grain, which the medium declares no field"):
        fields_of(MeshSpec(image=b"png"), model,
                  prefer(MeshSpec(image=b"png"), model.standards))


def test_a_number_that_arrives_out_of_bounds_is_refused_though_no_request_sent_it():
    """A default can come from a checkpoint marker or a recipe, where no wire model checks it."""
    with pytest.raises(ValueError, match=r"latents must be in \[1, 16384\], got 0"):
        lookup("latents", latents=0)


def test_a_field_a_model_accepts_with_no_standard_behind_it_is_refused():
    """Not silently denoised at zero tokens: the model has to say what it usually uses."""
    model = Varies("latents")
    model.standards.pop("latents")
    with pytest.raises(ValueError, match=r"accepts latents, which nothing answers"):
        fields_of(MeshSpec(image=b"png"), model,
                  prefer(MeshSpec(image=b"png"), model.standards))


def test_the_shipped_shape_model_accepts_every_field_the_medium_declares():
    """A declaration and a model's answer drifting apart is how a field goes mute."""
    assert set(Hunyuan3D21ShapeModel.MESH_FIELDS) == set(ALL)


def test_a_part_of_a_run_with_no_declared_weights_names_the_parts_there_are():
    """A stage run with nothing resident samples on memory that was never loaded, so the
    refusal is the answer and it has to say what was declared instead."""
    model = object.__new__(Hunyuan3D21ShapeModel)
    with pytest.raises(ValueError, match="no weights for the nonsense part") as caught:
        model.residency("nonsense")
    assert "prompt" in str(caught.value) and "cut" in str(caught.value)
