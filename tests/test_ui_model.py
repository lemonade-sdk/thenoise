"""Structural checks on the model chip and its chooser.

The page is plain scripts with no build step, so the ids that tie markup to JS are a
contract nothing enforces. These keep the two halves agreeing.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent / "thenoise" / "ui"
HTML = (ROOT / "index.html").read_text()
CSS = (ROOT / "style.css").read_text()
JS = {path.name: path.read_text() for path in (ROOT / "js").glob("*.js")}
MODEL_JS = JS["model.js"]
APP_JS = JS["app.js"]
FIELDS_JS = JS["fields.js"]

TAB_ROW = HTML.split('<div class="tabs">')[1].split('<div class="tabs-prefs">')[0]
RUN_BUTTONS = re.findall(r"'([\w-]+)'",
                         re.search(r"const RUN_BUTTONS = \[([^\]]*)\]", MODEL_JS).group(1))
PROGRESS_IDS = re.findall(r"(?:root|label|bar): '([\w-]+)'", MODEL_JS)


def _ids(markup):
    return set(re.findall(r'id="([^"]+)"', markup))


def test_the_chip_sits_in_the_tab_row_ahead_of_the_preferences():
    assert 'id="model_chip"' in TAB_ROW
    # Not a tab: switching medium rebuilds the tab set, and the chip must survive that — and
    # be reachable on a server with nothing loaded, when there are no tabs at all.
    chip_class = re.search(r'<button class="([^"]*)" id="model_chip"', TAB_ROW).group(1)
    assert "tab" not in chip_class.split()
    assert HTML.index('id="model_chip"') < HTML.index('id="sidebar_toggle"')


def test_every_id_the_chooser_looks_up_is_in_the_markup():
    wanted = set(re.findall(r"\$\('([\w-]+)'\)", MODEL_JS)) | set(PROGRESS_IDS)
    assert len(wanted) > 10
    assert wanted - _ids(HTML) == set()


def test_the_buttons_a_swap_blocks_are_the_real_run_buttons():
    assert RUN_BUTTONS and set(RUN_BUTTONS) <= _ids(HTML)
    # Server configuration, not the resident model: these stay clickable through a swap.
    assert not {"upscale_run", "cm_run"} & set(RUN_BUTTONS)


def test_a_swap_dims_exactly_the_buttons_it_refuses():
    start = CSS.index("body.swapping")
    rule = CSS[start:CSS.index("{", start)]
    assert sorted(re.findall(r"#([\w-]+)", rule)) == sorted(RUN_BUTTONS)


def test_a_banner_that_says_nothing_is_loaded_offers_the_chooser():
    banners = re.findall(r'(<div class="no-model hidden" id="[\w_]+">)'
                         r'([\s\S]*?)(?=<aside)', HTML)
    silent = [block for _, block in banners if "No model loaded" in block]
    assert len(silent) == 2
    for block in silent:
        assert "data-open-models" in block


def test_the_chooser_is_a_modal_the_other_modals_are_shaped_like():
    box = HTML.split('id="model_modal"')[1].split('id="info_modal"')[0]
    assert '<div class="backdrop"' in box
    assert '<div class="modal-box model-box">' in box
    assert 'id="model_close"' in box


def test_the_progress_row_is_the_shape_set_progress_reads():
    # `setProgress` unhides the container, writes the label, and sets the bar's width.
    row = re.search(r'<div class="job-progress hidden" id="model_progress"[\s\S]*?'
                    r'(?=<div class="model-actions")', HTML)
    assert row
    for id_ in PROGRESS_IDS:
        assert f'id="{id_}"' in row.group(0)
    assert "job-track" in row.group(0)


def test_the_recipe_defaults_are_written_by_the_boot_that_shapes_the_page():
    """A page loaded onto a model that is already resident has to fill its fields too, so the
    defaults are written inside `applyModelState` — which the boot and a swap both run — rather
    than in the chip's swap path."""
    before_boot = APP_JS.split("\napplyModelState();")[0]
    assert before_boot.count("applyRecipeDefaults(") == 2   # the definition and its one call
    assert APP_JS.count("applyRecipeDefaults(") == 2
    assert "applyRecipeDefaults" not in MODEL_JS


def test_a_recipe_writes_what_it_carries_and_a_record_only_what_it_did():
    # Two sources fill the same panes and mean different things by an absent key: a run's
    # record says the run had none and empties the box, a recipe has no opinion about an
    # option it omits. A `resolved` field splits them the other way -- echoing a run's
    # answer back would be an explicit ask for what the caller left to the model, while a
    # recipe's is the only way a checkpoint can be told a ladder shift its shapes hide.
    assert "function fillFields(prefix, names, meta, from = 'run')" in FIELDS_JS
    assert "if (value == null && from === 'recipe') continue;" in FIELDS_JS
    assert "if (field.resolved && from !== 'recipe') continue;" in FIELDS_JS
    assert "fillFields(prefix, names, defaults, 'recipe')" in APP_JS
    # A history entry still fills whole, prompt included.
    whole = "".join(JS.values())
    for site in ("fillFields(prefix, PANES[prefix], meta)",
                 "fillFields('mesh_', PANES.mesh_, item.meta)",
                 "fillFields('video_', PANES.video_, item.meta)"):
        assert site in whole


def test_model_js_loads_after_the_boot_it_reuses():
    scripts = re.findall(r'<script src="static/js/([\w.]+)"', HTML)
    assert scripts.index("model.js") > scripts.index("app.js")
    for name in ("helpers.js", "fields.js"):
        assert scripts.index(name) < scripts.index("app.js")
