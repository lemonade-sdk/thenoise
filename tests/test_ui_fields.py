"""The form is one table: ``js/fields.js`` describes every request field and builds the
controls, while ``index.html`` only says which category goes where. These tests hold the two
halves together — a field the table knows but the page never mounts is a knob that silently
stops being sent, and a control the markup writes by hand is a second description of it."""

import re

from ui_form import categories, field_detail, fields, figured, holds, mounts, page
from ui_form import page_ids, panes, scripts, table_source
from thenoise.mesh.options import VolumeOptions
from thenoise.utils.options import option_meta, option_names

# Enough of a form for the pane's arithmetic to run against: selects that remember, and a
# fillSelect that keeps the blank, as the browser's does.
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


def test_the_categories_arrive_in_the_order_the_table_names_them():
    table = fields()
    for prefix, names in panes().items():
        asked = mounts(prefix)
        order = []
        for group, _kind in asked:
            if group not in order:
                order.append(group)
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


def test_a_panes_categories_arrive_in_one_block_each():
    """A category is laid out as one block, so its fields cannot be split by another's."""
    table = fields()
    for prefix, names in panes().items():
        seen, last = set(), None
        for name in names:
            group = table[name]["group"]
            if group != last:
                assert group not in seen, (
                    f"{prefix or 'the still '}pane breaks the {group} category in two")
                seen.add(group)
                last = group


def test_every_declared_field_is_asked_for():
    asked = {name for names in panes().values() for name in names}
    unused = set(fields()) - asked
    assert not unused, f"declared and asked by nobody: {sorted(unused)}"


def test_only_the_writer_of_a_field_names_its_choices():
    """No `<option>` is written anywhere but for true and false: every list a control can
    hold — solvers, attention methods, a shape model's own steps — comes from the server."""
    named = set(re.findall(r'<option value="([a-z0-9]*)"', page() + table_source()))
    assert named <= {"", "true", "false"}, named
    for field in ("sampler", "attention", "latents", "octree_resolution", "bounds",
                  "mc_level", "pixel_upscaler", "ref_method"):
        assert "options:" not in field_detail(field), f"{field} lists names of its own"


def test_the_table_builds_the_ids_the_rest_of_the_page_looks_up_by():
    """`#upscale_field` hides with the model, `#video_final_res` reads out what a run
    delivers: the table is the only thing that can name them."""
    source = table_source()
    for built in ('id="${id}_field"', 'id="${prefix}lora_ac"', 'id="${prefix}swap"',
                  'id="${prefix}${group}_note"', 'id="${prefix}${readout}"'):
        assert built in source, f"the table no longer builds {built}"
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


# ------------------------------------------------------------------ the shape menus


def test_the_page_hands_the_model_s_numbers_to_the_control_that_shows_them():
    """Plain scripts have no import to lean on."""
    assert "data.figures" in scripts()["app.js"], "the figures are not read"
    assert "fillFigures(figures)" in scripts()["app.js"], "the steps are not offered"


def test_a_menu_the_answer_omits_is_not_left_holding_the_previous_models_steps():
    """A model swap takes the numbers with it: the loop walks the pane's menus, so one the
    answer omits comes back empty rather than stale."""
    app = scripts()["app.js"]
    assert "for (const name of FIGURED)" in app, "the menu loop follows the payload"
    assert "Object.entries(figures" not in app


def test_every_option_with_words_to_offer_has_a_menu_on_the_page():
    offered = {name for name in option_names(VolumeOptions)
               if option_meta(VolumeOptions, name).get("rungs")}
    assert figured() == offered, "a rung with no menu is a number nobody can choose"
