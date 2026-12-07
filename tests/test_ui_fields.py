"""The form is one table: ``js/fields.js`` describes every request field and builds the
controls, while ``index.html`` only says which category goes where. These tests hold the two
halves together — a field the table knows but the page never mounts is a knob that silently
stops being sent, and a control the markup writes by hand is a second description of it."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from ui_form import categories, field_detail, fields, fields_with_rungs, holds, mounts
from ui_form import page, page_ids, panes, rungs, scripts, table_source
from thenoise.mesh.options import VolumeOptions
from thenoise.utils.options import option_names

node = shutil.which("node")

# Enough of a form for the pane's arithmetic to run against: selects that remember, and a
# fillSelect that keeps the blank, as the browser's does.
_SHIM = """
const SELECTS = {};
function el(id) {
  if (!SELECTS[id]) {
    const sel = {id, value: '', options: [{value: '', textContent: 'ask nothing'}]};
    Object.defineProperty(sel, 'innerHTML', {set() { this.options = []; }});
    sel.appendChild = (opt) => { sel.options.push(opt); };
    SELECTS[id] = sel;
  }
  return SELECTS[id];
}
const $ = el;
const document = {createElement: () => ({value: '', textContent: ''}),
                  getElementById: el, addEventListener: () => {},
                  querySelectorAll: () => []};
function fillSelect(sel, names, label) {
  const blank = sel.options.find(one => one.value === '');
  sel.innerHTML = '';
  if (blank) sel.appendChild(blank);
  for (const name of names) {
    const opt = document.createElement('option');
    opt.value = name;
    opt.textContent = label ? label(name) : name;
    sel.appendChild(opt);
  }
}

{fields}

const offered = (name) => el('mesh_' + name).options
  .filter(one => one.value !== '').map(one => [one.value, one.textContent]);
const answers = {};
fillMenus({octree_resolution: {figure: 384, low: 8, high: 768},
           latents: {figure: 4096, low: 1, high: 16384},
           bounds: {figure: 1.01, low: 0.05, high: 8},
           mc_level: {figure: 0.001953125, low: -0.5, high: 0.5},
           scale: {figure: 1, low: 0.001, high: 1000}});
answers['shaped'] = {octree_resolution: offered('octree_resolution'),
                     latents: offered('latents'), bounds: offered('bounds'),
                     mc_level: offered('mc_level'), scale: offered('scale')};
fillMenus({octree_resolution: {figure: 700, low: 8, high: 768}});
answers['near_the_edge'] = offered('octree_resolution');
fillMenus({});
answers['unfigured'] = offered('octree_resolution');
fillMenus({octree_resolution: {figure: 384, low: 8, high: 768}});
fillMenus(null);
answers['silent_health'] = offered('octree_resolution');
fillMenus({mc_level: {figure: 0.001953125, low: -0.5, high: 0.5}});
answers['read_back'] = [FIELDS.mc_level.info(0.001953125), FIELDS.mc_level.info(0.1),
                        FIELDS.mc_level.info(0.123)];
process.stdout.write(JSON.stringify(answers));
"""


def menus(tmp_path: Path) -> dict:
    """What the pane puts in its shape menus for a set of figures."""
    if node is None:
        pytest.skip("no node on this machine to run the pane's menus")
    script = tmp_path / "menus.js"
    script.write_text(_SHIM.replace("{fields}", table_source()))
    res = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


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
    """No `<option>` is written anywhere but for true and false: the solver names and a
    model's attention methods come from the server, and a shape knob's choices are built
    here from words the table pairs with the model's own figure."""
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

def test_a_rung_is_written_for_every_knob_the_server_answers_with():
    """The pane owns the words; the server owns what they are ratios of."""
    assert set(fields_with_rungs()) == set(option_names(VolumeOptions))
    for name, own in (("octree_resolution", 4), ("latents", 3), ("bounds", 4),
                      ("mc_level", 4), ("scale", 4)):
        assert len(rungs(name)) == own, name


def test_each_new_model_is_handed_to_the_table_that_builds_the_menus():
    """Plain scripts have no import to lean on."""
    assert "data.figures" in scripts()["app.js"], "the figures are not read"
    assert "fillMenus(figures)" in scripts()["app.js"], "the menus are not rebuilt at a swap"


def test_a_word_is_the_loaded_models_own_figure_scaled(tmp_path):
    got = menus(tmp_path)["shaped"]
    assert got["octree_resolution"] == [["96", "draft"], ["192", "coarse"],
                                        ["384", "standard"], ["768", "ultra"]]
    assert got["latents"] == [["2048", "lean"], ["4096", "standard"], ["8192", "detailed"]]
    assert got["bounds"] == [["0.909", "tight"], ["1.01", "standard"], ["1.212", "roomy"],
                             ["1.515", "wide"]]
    assert got["scale"] == [["0.5", "\u00d70.5"], ["1", "\u00d71"], ["2", "\u00d72"],
                            ["4", "\u00d74"]]


def test_a_menu_stops_where_a_request_would_be_refused(tmp_path):
    """A step a request would be refused for is gone, and the words walk down with the
    steps that survive."""
    assert menus(tmp_path)["near_the_edge"] == [["175", "draft"], ["350", "coarse"],
                                                ["700", "standard"]]


def test_a_knob_the_model_fixes_no_figure_for_offers_nothing(tmp_path):
    assert menus(tmp_path)["unfigured"] == []


def test_a_health_answer_that_never_arrived_leaves_the_menus_alone(tmp_path):
    """No answer is not a model that answered nothing."""
    assert menus(tmp_path)["silent_health"] == [["96", "draft"], ["192", "coarse"],
                                                ["384", "standard"], ["768", "ultra"]]


def test_the_number_a_finished_run_shows_is_one_the_menu_had_a_word_for(tmp_path):
    assert menus(tmp_path)["read_back"] == ["standard", "1/10", "0.123"]
