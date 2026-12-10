"""The form is one table: ``js/fields.js`` describes every request field and builds the
controls, while ``index.html`` only says which category goes where. These tests hold the two
halves together — a field the table knows but the page never mounts is a knob that silently
stops being sent, and a control the markup writes by hand is a second description of it."""

import re

from ui_form import categories, field_detail, fields, holds, mounts, page, page_ids, panes
from ui_form import scripts, table_source


def test_the_page_holds_a_place_for_every_category_the_table_names():
    """A category arrives where the page asks for it: ``data-fields`` for the knobs asked
    outright, ``data-tail`` for the ones folded away. Ask for neither and the knob leaves the
    form without a word."""
    table = fields()
    assert {one.group(1) for one in
            re.finditer(r'<aside class="sidebar" data-pane="([a-z_]*)">', page())
            } == set(panes())
    for prefix, names in panes().items():
        asked = mounts(prefix)
        for group in categories(names, table):
            want = ([] if not holds(names, group, "core", table) else ["fields"]) \
                + ([] if not holds(names, group, "fine", table) else ["tail"])
            got = [kind for one, kind in asked if one == group]
            assert got == want, (
                f"{prefix or 'the still '}pane mounts the {group} category as {got}, "
                f"the table has {want}")
        spare = [one for one, _ in asked if one not in categories(names, table)]
        assert not spare, f"{prefix or 'the still '}pane mounts {spare}, which it does not ask"


def test_a_pane_mounts_its_categories_whole_and_in_the_tables_order():
    """A category split across the page is laid out in pieces, and a tail asked for before
    the knobs beside it arrives above the thing it finishes."""
    table = fields()
    for prefix, names in panes().items():
        asked = mounts(prefix)
        order = list(dict.fromkeys(group for group, _kind in asked))
        assert order == categories(names, table), (
            f"{prefix or 'the still '}pane mounts {order}, "
            f"the table names {categories(names, table)}")
        for group in order:
            kinds = [kind for one, kind in asked if one == group]
            assert kinds in (["fields"], ["tail"], ["fields", "tail"]), (
                f"{prefix}{group}'s tail is asked for before the knobs beside it")


def test_no_pane_hands_writes_a_field_the_table_describes():
    """A control the markup spells out is a second description of that field: it stops
    matching the table the moment the table changes, and the table never sees the change."""
    hand_written = set(re.findall(r'<(?:input|select|textarea)\b[^>]*\bid="([^"]+)"', page()))
    for prefix, names in panes().items():
        built = {prefix + name for name in names} | {f"{prefix}{name}_field" for name in names}
        clash = sorted(hand_written & built)
        assert not clash, f"{prefix or 'the still '}pane writes {clash} out by hand"


def test_every_declared_field_is_asked_for():
    asked = {name for names in panes().values() for name in names}
    unused = set(fields()) - asked
    assert not unused, f"declared and asked by nobody: {sorted(unused)}"


def test_only_the_writer_of_a_field_names_its_choices():
    """A menu the page fills itself names nothing but asking for nothing: the solver names,
    a shape knob's realistic range and a model's attention methods all come from the
    server, so a model that answers differently needs no change to the page."""
    named = set(re.findall(r'<option value="([a-z0-9]*)"', page() + table_source()))
    assert named <= {"", "true", "false"}, named
    for field in ("sampler", "attention", "latents", "octree_resolution", "bounds",
                  "mc_level", "pixel_upscaler", "ref_method"):
        assert "options:" not in field_detail(field), f"{field} lists names of its own"


def test_the_table_builds_the_ids_the_rest_of_the_page_looks_up_by():
    """Every declared field lands in a ``<prefix><name>_field`` container, which is how the
    page hides the ones a model does not answer for."""
    assert page_ids() >= {f"{prefix}{name}_field"
                          for prefix, names in panes().items() for name in names}


def test_a_container_the_page_lays_out_is_tucked_away_by_class():
    """`.group`, `.collapse` and `.row` are flex in the stylesheet, and an author rule beats
    the browser's own `[hidden]` one — so the only thing that hides a container is the
    `.hidden` class."""
    attributed = [name for name, source in scripts().items()
                  if re.search(r"\.hidden\s*=", source)]
    assert not attributed, f"{attributed} hide with the attribute, which a flex box ignores"


def test_the_table_is_loaded_before_the_scripts_that_read_it():
    scripts = re.findall(r'<script src="static/js/([a-z]+)\.js"', page())
    assert scripts[:2] == ["fields", "helpers"], scripts


def test_no_shape_field_writes_edges_the_server_answers():
    """A limit typed into this table is a second answer to a question `/health` answers, and
    the first one to go stale when the model or the declaration changes."""
    marked = [one for one in fields() if "modelOnly: true" in field_detail(one)]
    assert marked
    for name in marked:
        detail = field_detail(name)
        assert not any(bound in detail for bound in ("min:", "max:", "step:")), name


def test_a_shape_field_a_model_may_not_accept_is_marked_for_hiding():
    """A hidden field is never sent, so the table has to know which fields a model may
    not accept: the medium's declaration, less what every shape model answers."""
    from thenoise.mesh.options import ShapeOptions
    from thenoise.models.mesh_base import MeshModel
    from thenoise.utils.options import option_names

    marked = {name for name in fields() if "modelOnly: true" in field_detail(name)}
    assert marked == set(option_names(ShapeOptions)) - set(MeshModel.MESH_FIELDS)
