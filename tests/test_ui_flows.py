"""What the Generate page shows per medium, in a real DOM.

Temporary scaffolding for the UI restructure (one flow whose settings are tabs, dropzones in
Main, the start screen). It boots the shipped scripts in jsdom against stand-in routes, so it
catches what is invisible until a browser is open: an exception in the boot path, a field a
flow counts but never renders, a tab that opens on another tab's settings, a medium whose
options survive a model switch. Once the flows are hand-verified on a real model these go away.

Needs node and jsdom outside the repository:
    npm install --prefix /tmp/domtest jsdom
Point JSDOM_PATH somewhere else to override.
"""
import json
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_HARNESS = _ROOT / "tests" / "ui_dom.js"
JSDOM = os.environ.get("JSDOM_PATH", "/tmp/domtest/node_modules/jsdom")
MEDIUMS = ("image", "video", "mesh")

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not Path(JSDOM).exists(),
    reason="needs node and jsdom (npm install --prefix /tmp/domtest jsdom)",
)


@lru_cache(maxsize=None)
def _run(*flags: str) -> dict:
    out = subprocess.run(["node", str(_HARNESS), *flags], capture_output=True, text=True,
                         cwd=_ROOT, timeout=120)
    assert out.returncode == 0, f"the harness exited {out.returncode}\n{out.stderr[-3000:]}"
    try:
        report = json.loads(out.stdout)
    except json.JSONDecodeError:
        raise AssertionError(f"the harness said nothing useful:\n{out.stdout[-3000:]}") from None
    if "fatal" in report:
        raise AssertionError(report["fatal"])
    for name, state in _states(report):
        _clean(name, state)
    return report


def _states(report: dict) -> list:
    named = [(name, report[name]) for name in ("first", "after_switch", "after_click",
                                               "after_attach", "after_type", "after_run")
             if name in report]
    walked = [(f"step {one['step']}", one) for one in report.get("steps", [])]
    return named + walked


def _clean(where: str, state: dict) -> None:
    """The page ran without a sound of its own, and asked for nothing it had not drawn."""
    assert state["problems"] == [], f"{where}: the page errored or complained: {state['problems']}"
    counted = {p: names for p, names in state["panes_without_input"].items() if names}
    assert counted == {}, f"{where}: fields a pane counts but never draws: {counted}"
    assert state["looked_but_absent"] == [], f"{where}: inputs looked for and not drawn: {state}"


def _first(*flags: str) -> dict:
    return _run(*flags)["first"]


def _tab(state: dict, medium: str, tab_id: str) -> dict:
    tabs = state["tabs"][medium]
    found = [one for one in tabs if one["id"] == tab_id]
    assert found, f"the {medium} flow has no {tab_id} tab, only {[o['id'] for o in tabs]}"
    return found[0]


def _open(state: dict, medium: str) -> list:
    return [one["id"] for one in state["tabs"][medium] if one["panel"]]


def _marked(state: dict, medium: str) -> list:
    return [one["id"] for one in state["tabs"][medium] if one["active"]]


def test_coming_back_from_a_tool_view_brings_generate_back():
    """The bar hides every view whose name the clicked tab does not carry, so a tab wired to
    nothing leaves a header over an empty page instead of the form the user left."""
    steps = _run("image", "--view", "upscale,generate")["views"]
    assert [one["view"]["shown"] for one in steps] == [["view-upscale"], ["view-generate"]]
    assert [one["view"]["active_tab"] for one in steps] == [["upscale"], ["generate"]]
    assert steps[-1]["view"]["stage"] and steps[-1]["view"]["run"]


def test_the_track_moves_the_setting_it_mirrors():
    """The form copies every box onto its track. That copy used to run before the drag's own
    handler and put the handle straight back, so the knob could never be moved."""
    state = _run("image", "--drag", "steps=41")["after_drag"]
    slide = state["widgets"]["image"]["steps"]
    assert (slide["value"], slide["handle"]) == ("41", "41"), slide
    sent = _run("image", "--drag", "steps=41", "--runs", "1")["after_run"]["sent"]
    assert sent["/jobs/text2image"]["steps"] == 41, sent


def test_an_unset_track_says_so_instead_of_claiming_zero():
    """An empty box asks the model; a handle parked at the end of the track would claim the
    run had one step."""
    state = _run("image", "--type", "steps=", "--focus")["after_type"]
    assert state["widgets"]["image"]["steps"]["inert"] is True


def test_a_cell_press_writes_the_setting_the_run_is_asked_for():
    """The cells are paint over the select that carries the value; a press that only moved
    pixels would send the format the page appears to have chosen."""
    state = _run("image", "--tap", "output_format=webp")["after_tap"]
    cells = state["widgets"]["image"]["format"]
    assert cells["value"] == "webp", cells
    assert [one[0] for one in cells["cells"] if one[1]] == ["webp"], cells
    sent = _run("image", "--tap", "output_format=webp", "--runs", "1")["after_run"]["sent"]
    assert sent["/jobs/text2image"]["output_format"] == "webp", sent


def test_the_bar_draws_glyphs_rather_than_text_characters():
    """One icon set, in-tree, for every control: a `\u2630` or `\u2193` renders differently in every
    font and platform, and a button whose glyph the font lacks is an empty box."""
    icons = _first("image")["icons"]
    assert [one[1] for one in icons["tabs"]] == [True, True, True], icons["tabs"]
    assert (icons["chip_caret"] and icons["prefs"] and icons["theme"]
            and icons["sidebar"])
    assert icons["swap"] >= 1
    assert all(one[1] for one in icons["tools"]), icons["tools"]
    assert icons["stray"] == [], icons["stray"]


def test_no_heading_is_left_over_nothing():
    """The shape medium asks for no words, so its Main tab must not open with `Prompt`."""
    assert "Prompt" not in _tab(_first("mesh"), "mesh", "main")["heads"]


def test_the_seed_is_asked_with_the_ask():
    """Kept in Main on purpose: it is the one number a person copies between runs."""
    for medium in MEDIUMS:
        assert "seed" in _tab(_first(medium), medium, "main")["fields"], medium


def test_only_the_prompt_has_a_bar_to_hide_behind():
    """A negative prompt is an optional ask the form can keep off screen; a picture to edit is the
    one thing that changes what the run is, so its slot sits on the form where it can be seen —
    and a shape has neither."""
    main = _tab(_first("image"), "image", "main")
    assert main["folded"] == ["negative_prompt"], main["folded"]
    assert "prompt" in main["fields"] and "prompt" not in main["folded"]
    assert _tab(_first("mesh"), "mesh", "main")["folded"] == []


def test_a_closed_bar_says_what_it_hides_and_what_is_behind_it():
    """Nothing the page holds may go unnoticed behind a bar."""
    state = _run("image", "--type", "negative_prompt=cartoon, blurry text")["after_type"]
    assert _tab(state, "image", "main")["fold_words"] == [
        "Add a negative prompt \u00b7 cartoon, blurry text"]


def test_a_folded_answer_is_still_sent():
    """The bar hides room, not intent: a value behind a closed fold still reaches the wire."""
    report = _run("image", "--type", "negative_prompt=no text in the sky", "--run")
    body = report["after_run"]["sent"]["/jobs/text2image"]
    assert body["negative_prompt"] == "no text in the sky", body


def test_the_box_a_picture_lands_in_opens():
    """Once the picture is in, the run is about it: the box shows and the button says Edit."""
    report = _run("image", "--attach", "refs", "--run")
    assert report["attached_count"] == 1
    assert "refs" not in _tab(report["after_attach"], "image", "main")["folded"]
    assert report["after_attach"]["run_word"] == "Edit"
    assert "/jobs/edit" in report["after_run"]["sent"], report["after_run"]["sent"]


def test_a_finished_run_lands_in_the_filmstrip():
    """The strip is the stage\'s own column: a result that cannot be reached back is lost."""
    state = _run("image", "--run")["after_run"]
    assert state["strip"]["image"] == {"shown": True, "items": 1}
    assert state["strip"]["video"]["items"] == 0


def test_the_filmstrip_keeps_its_earlier_pictures():
    """Two runs in a row: the stage revokes the handle it made for the first answer, and the
    strip used to be handed that same one — which blanked every older entry."""
    holds = _run("image", "--runs", "2")["after_run"]["strip_holds"]["image"]
    assert len(holds) == 2, holds
    assert [one["gone"] for one in holds] == [False, False], holds
    assert len({one["src"] for one in holds}) == 2, holds


def test_a_picture_picked_from_history_survives_the_next_run():
    """Picking hands the stage a handle the strip owns. Revoking it on the next answer blanked
    the picture in view and the thumbnail it came from."""
    steps = _run("image", "--script", "run,run,pick,run")["steps"]
    picked, after = steps[2], steps[3]
    assert picked["stage"]["image"]["src"] in [one["src"] for one in picked["strip_holds"]["image"]]
    assert [one["gone"] for one in after["strip_holds"]["image"]] == [False] * 3, after["strip_holds"]
    assert after["stage"]["image"]["gone"] is False
    assert after["stage"]["image"]["src"] not in [one["src"] for one in after["strip_holds"]["image"]]


def test_a_finished_run_arms_the_buttons_over_the_picture():
    """Settings, the picture across the whole screen, sending it back as a reference and Download
    are the point of the stage; they appear with the result and with nothing else."""
    state = _run("image", "--run")["after_run"]
    assert state["stage_actions"]["image"] == [
        "info", "full", "ref", "upscale", "download"]
    assert state["status"].endswith("s"), state["status"]


def test_the_picture_on_the_stage_becomes_the_next_runs_reference():
    """Copy-as-reference is the whole path, not a thumbnail: the finished picture lands in the
    reference slot, and a slot holding a picture is what routes the next run — a run with a
    reference is an edit, decided by the slot and by nothing else."""
    report = _run("image", "--runs", "2", "--asref")
    assert report["after_ref"]["refs_held"] == 1, report["after_ref"]["refs_held"]
    jobs = [one for one in report["after_run"]["requests"] if one.startswith("/jobs/")]
    assert "/jobs/edit" in jobs, jobs


def test_only_the_loaded_mediums_flow_is_offered():
    for medium in MEDIUMS:
        assert _first(medium)["flow_shown"] == [medium]


def test_one_tab_is_open_and_only_its_panel_is_drawn():
    """The bug: every panel left visible, so Main showed the whole flow at once."""
    for medium in MEDIUMS:
        state = _first(medium)
        assert _marked(state, medium) == ["main"], f"{medium}: several tabs look chosen"
        assert [one["id"] for one in state["tabs"][medium]
                if one["aria_selected"] == "true"] == ["main"]
        assert _open(state, medium) == ["main"], f"{medium}: several panels are drawn"


def test_opening_a_tab_moves_the_panel_and_the_underline_together():
    report = _run("image", "--click", "sampling")
    before, after = report["first"], report["after_click"]
    assert _marked(before, "image") == _open(before, "image") == ["main"]
    assert _marked(after, "image") == _open(after, "image") == ["sampling"]


def test_the_pictures_to_work_from_sit_with_the_words():
    """A dropzone is an option of the same request, not a mode of its own."""
    assert "refs" in _tab(_first("image"), "image", "main")["fields"]
    video = _tab(_first("video"), "video", "main")["fields"]
    assert {"first", "guides", "duration"} <= set(video), video
    assert "views" in _tab(_first("mesh"), "mesh", "main")["fields"]
    for medium in MEDIUMS:
        ids = [one["id"] for one in _first(medium)["tabs"][medium]]
        assert not {"editing", "refs"} & set(ids), f"{medium} still keeps its pictures apart"


def test_a_clip_is_measured_in_the_main_options():
    """Duration is how the user thinks about a clip; frames and fps are how the model does."""
    state = _first("video")
    assert "duration" in _tab(state, "video", "main")["fields"]
    assert {"frames", "fps"} <= set(_tab(state, "video", "sampling")["fields"])


def test_a_frame_the_model_cannot_take_is_not_offered():
    """The stand-in video model has no first-and-last, so its last frame stays away."""
    main = _tab(_first("video"), "video", "main")
    assert "first" in main["fields"] and "last" not in main["fields"]


def test_the_reference_knobs_sit_with_the_other_knobs():
    """How references are conditioned is a sampling decision, not part of the ask — and not
    an optimization either."""
    for medium in ("image", "video"):
        state = _first(medium)
        main = _tab(state, medium, "main")["fields"]
        sampling = _tab(state, medium, "sampling")["fields"]
        assert not {"ref_method", "optimizations"} & set(main), f"{medium}: still in Main: {main}"
        assert "ref_method" in sampling, f"{medium}: {sampling}"
        assert "optimizations" not in sampling, f"{medium}: {sampling}"


def test_the_optimizations_have_their_own_tab_last():
    """The switches are the tab's whole content, and the tab closes every other one: the
    form ends with how fast it may run."""
    for medium in ("image", "video", "mesh"):
        ids = [one["id"] for one in _first(medium)["tabs"][medium]]
        assert ids[-1] == "optimizations", f"{medium}: {ids}"
    for medium in ("image", "video"):
        opts = _tab(_first(medium), medium, "optimizations")
        assert opts["tab"] is True and opts["fields"] == ["optimizations"]


def test_the_optimization_switches_offer_exactly_the_names_the_model_answers():
    """One switch per published name, drawn as the run would take them: an untouched field
    is the model's own answer, not an empty list. The quick answers stand above them."""
    box = _first("image")["optimizations"]
    assert box["hidden"] is False
    assert box["value"] == ""
    assert box["toggles"] == [["int8_attention", True], ["sparse_attention", False]]
    assert box["quick"] == ["default", "exact", "fast"]


def test_the_recipe_winning_default_travels_on_the_wire():
    """A recipe's own list is what the switches show and what runs: the engine never reads
    the recipe, so the field must not collapse back into the empty box."""
    box = _first("video")["optimizations"]
    assert box["value"] == "sparse_attention"
    assert box["toggles"] == [["int8_attention", False], ["sparse_attention", True]]
    sent = _run("video", "--type", "prompt=a cart crossing snow",
                "--run")["after_run"]["sent"]["/jobs/video"]
    assert sent["optimizations"] == ["sparse_attention"]


def test_the_optimizations_taken_are_the_ones_the_run_sends():
    """The switches flip against the model's answer: adding a name sends the list with it,
    and taking the added one back is the default again — no key on the wire."""
    added = _run("image", "--type", "prompt=a lighthouse at dusk",
                 "--optimize", "sparse_attention", "--run")
    asked = added["after_optimize"]["optimizations"]
    assert asked["value"] == "int8_attention,sparse_attention"
    assert [one for one, on in asked["toggles"] if on] == ["int8_attention",
                                                           "sparse_attention"]
    assert added["after_run"]["sent"]["/jobs/text2image"]["optimizations"] == [
        "int8_attention", "sparse_attention"]
    back = _run("image", "--type", "prompt=a lighthouse at dusk",
                "--optimize", "sparse_attention,sparse_attention", "--run")
    assert back["after_optimize"]["optimizations"]["value"] == ""
    assert "optimizations" not in back["after_run"]["sent"]["/jobs/text2image"]
    # A name taken away from the default is the list without it; the empty list is `none`.
    fewer = _run("image", "--type", "prompt=a lighthouse at dusk",
                 "--optimize", "int8_attention", "--run")
    assert fewer["after_optimize"]["optimizations"]["value"] == "none"
    assert fewer["after_run"]["sent"]["/jobs/text2image"]["optimizations"] == []


def test_the_quick_answers_set_the_switches_and_let_go():
    """Default, Exact and Fast write the field and keep no state of their own: exact is
    nothing computing loosely, fast every published name, and default the model's answer —
    which the field then writes as nothing extra."""
    exact = _run("image", "--type", "prompt=a lighthouse at dusk",
                 "--quick", "exact", "--run")
    assert exact["after_quick"]["optimizations"]["value"] == "none"
    assert all(not on for _, on in exact["after_quick"]["optimizations"]["toggles"])
    assert exact["after_run"]["sent"]["/jobs/text2image"]["optimizations"] == []
    fast = _run("image", "--type", "prompt=a lighthouse at dusk",
                "--quick", "fast", "--run")
    assert fast["after_quick"]["optimizations"]["value"] == (
        "int8_attention,sparse_attention")
    assert all(on for _, on in fast["after_quick"]["optimizations"]["toggles"])
    assert fast["after_run"]["sent"]["/jobs/text2image"]["optimizations"] == [
        "int8_attention", "sparse_attention"]
    back = _run("image", "--type", "prompt=a lighthouse at dusk",
                "--quick", "exact", "--quick", "default", "--run")
    assert back["after_quick"]["optimizations"]["value"] == ""
    assert [one for one, on in back["after_quick"]["optimizations"]["toggles"] if on] == [
        "int8_attention"]
    assert "optimizations" not in back["after_run"]["sent"]["/jobs/text2image"]


def test_a_model_that_answers_no_names_loses_the_whole_tab():
    """No permission, no question: a model answering no names takes the switches, the field
    and the tab itself away."""
    report = _run("image", "--switch", "other")
    assert report["first"]["optimizations"]["hidden"] is False
    gone = report["after_switch"]["optimizations"]
    assert gone["hidden"] is True and gone["toggles"] == []
    assert "optimizations" not in [
        one["id"] for one in report["after_switch"]["tabs"]["image"] if one["tab"]]


def test_a_shown_tab_never_opens_on_nothing():
    for medium in MEDIUMS:
        for tab in _first(medium)["tabs"][medium]:
            if tab["tab"]:
                assert tab["fields"] or tab["knobs"], f"{medium}/{tab['id']} is empty"


def test_the_shape_keeps_its_own_questions_apart():
    state = _first("mesh")
    assert "views" in _tab(state, "mesh", "main")["fields"]
    assert {"steps", "sigmas"} <= set(_tab(state, "mesh", "sampling")["fields"])
    assert _tab(state, "mesh", "post")["knobs"] > 0


def test_with_no_model_the_page_asks_what_to_make():
    state = _first("image", "--empty")
    assert state["start_shown"]
    assert state["start_cards"] == ["Image", "Video", "Shape", "Upscale", "Map"]


def test_the_first_model_ends_the_question_and_opens_one_tab():
    report = _run("image", "--empty", "--switch", "image")
    assert report["first"]["start_shown"]
    assert not report["after_switch"]["start_shown"]
    assert _marked(report["after_switch"], "image") == _open(report["after_switch"], "image") \
        == ["main"]


def test_switching_models_leaves_the_other_mediums_options_behind():
    report = _run("image", "--switch", "video")
    before, after = report["first"], report["after_switch"]
    assert after["flow_shown"] == ["video"]
    assert "refs" in _tab(before, "image", "main")["fields"]
    assert "duration" in _tab(after, "video", "main")["fields"]
    assert _marked(after, "video") == _open(after, "video") == ["main"]


def test_switching_to_a_shape_replaces_the_clip_options():
    report = _run("video", "--switch", "mesh")
    after = report["after_switch"]
    assert after["flow_shown"] == ["mesh"]
    assert "views" in _tab(after, "mesh", "main")["fields"]
    assert "duration" not in _tab(after, "mesh", "main")["fields"]


def test_a_new_recipe_withdraws_what_it_wrote_and_keeps_what_was_typed():
    """The second stand-in image model gives no size and a different step count."""
    report = _run("image", "--switch", "other")
    before = _tab(report["first"], "image", "main")["values"]
    after = _tab(report["after_switch"], "image", "main")["values"]
    assert before["width"] == "1024"
    assert after["width"] == "", "the previous model's size rode along"
    assert after["prompt"] == "a lighthouse at dusk"
    steps = _tab(report["after_switch"], "image", "sampling")["values"]["steps"]
    assert steps == "40", steps


def test_a_model_that_cannot_edit_loses_the_dropzone():
    report = _run("image", "--switch", "other")
    assert "refs" in _tab(report["first"], "image", "main")["fields"]
    assert "refs" not in _tab(report["after_switch"], "image", "main")["fields"]


#: What each medium delivers when nobody has touched the row: its own container leads the list.
DEFAULT_FORMAT = {"image": "png", "video": "mp4", "mesh": "glb"}


def test_the_format_selector_offers_the_containers_the_writers_have():
    """A medium whose list drifted from its encoder offers a format the server then refuses. The
    options are read off the mounted select, so the page is checked rather than its source."""
    from thenoise.mesh.spec import OUTPUT_FORMATS as MESH
    from thenoise.utils.png import IMAGE_ENCODERS
    from thenoise.video.spec import OUTPUT_FORMATS as VIDEO

    for medium, writers in (("image", IMAGE_ENCODERS), ("video", VIDEO), ("mesh", MESH)):
        offered = _first(medium)["formats"]
        assert "" not in offered, offered     # a container is always chosen, never left to chance
        assert offered, f"{medium} offers no container at all"
        assert offered[0] == DEFAULT_FORMAT[medium], offered
        assert set(offered) <= set(writers), (medium, offered, list(writers))


def test_a_running_job_reports_the_rate_it_measured_and_no_forecast():
    """The line gains the rate it watched the model do, and refuses the promise it cannot keep:
    the seconds remaining are a guess about work that has not happened yet."""
    pace = _run("image", "--run")["after_run"]["pace"]
    assert not pace["shown"], "the progress row stayed up after the job ended"
    assert "/12" in pace["label"], pace["label"]
    assert "s/it" in pace["label"], pace["label"]
    assert "left" not in pace["label"], f"a forecast was promised: {pace['label']}"


def test_a_field_slider_repaints_when_its_knob_moves():
    """The size popup's sliders paint in their own builder; a field's slider is mirrored by
    `syncSlide`, and a mirror that moves the thumb and leaves the accent behind reads as though
    the step count had not changed."""
    slid = _run("image", "--slide", "40")["slide"]
    assert slid["box"] == "40", slid
    # the painted part reaches the knob, wherever this build's ceiling sits
    assert float(slid["after"]) == pytest.approx(40 / int(slid["max"])), slid
    assert slid["before"] != slid["after"], slid


def test_a_method_is_only_sent_with_the_reference_it_describes():
    """Copy the settings of a finished edit and turn the editing off, and the page is left holding
    a reference method with no reference — which the server refuses outright. What decides is what
    the request carries, so the method goes with the picture."""
    off = _run("image", "--attach", "refs", "--detach", "refs",
               "--script", "set=ref_method=index,run")["steps"][-1]
    assert off["ref_method"]["value"] == "index", off["ref_method"]
    assert list(off["sent"]) == ["/jobs/text2image"], off["sent"]
    assert "ref_method" not in off["sent"]["/jobs/text2image"], off["sent"]


def test_a_reference_keeps_its_method_on_the_wire():
    """The same field must survive the run that does carry the picture, or the refusal would have
    been fixed by simply never sending the setting."""
    on = _run("image", "--attach", "refs",
              "--script", "set=ref_method=index,run")["steps"][-1]
    assert list(on["sent"]) == ["/jobs/edit"], on["sent"]
    assert on["sent"]["/jobs/edit"]["ref_method"] == "index", on["sent"]


def test_a_restored_knob_repaints_its_own_line():
    """A re-picked picture writes the popup's knobs rather than dragging them, and a thumb follows
    a written value on its own while the accent does not — so the knob lands on the restored
    number and the yellow line stays where the previous picture left it."""
    knob = _run("image", "--apply", "saturation=1.5")["applied"]["knob"]
    assert knob["id"] == "saturation", knob
    assert knob["value"] == "150", knob   # the popup keeps its own hundredth-unit scale
    assert knob["accent"] == "0.75", knob


def test_a_restored_setting_moves_the_knob_and_the_accent_with_the_number():
    """Re-picking a picture writes its numbers into the boxes; the knob and the painted part mirror
    those numbers and hear nothing about the write, so a pick that only fills the boxes leaves the
    widgets describing the picture that was showing before it."""
    applied = _run("image", "--apply", "steps=33")["applied"]["slide"]
    assert applied["box"] == "33", applied
    assert applied["handle"] == "33", applied
    assert float(applied["accent"]) == pytest.approx(33 / int(applied["max"])), applied


def test_a_number_over_the_ceiling_stays_numbered_and_parks_the_knob():
    """The track spans where a useful request lands and the box stays free: a bigger number is
    kept as written — the server decides, and a slider that rewrote the request would be a second
    answer to the same question — while the knob says "at the end" rather than pretending."""
    over = _run("image", "--apply", "steps=180")["applied"]["slide"]
    assert over["box"] == "180", f"the widget rewrote what was asked: {over}"
    assert int(over["handle"]) == int(over["max"]), f"the knob did not park: {over}"
    assert float(over["accent"]) == 1.0, over


def test_an_empty_number_leaves_the_knob_no_value_of_its_own():
    """A number erased back to nothing means the model decides, which the rail says by dimming;
    a knob left where the erased number was claims a value the request will not carry."""
    cleared = _run("image", "--apply", "steps=33", "--clear", "steps")["cleared"]["slide"]
    assert cleared["box"] == "", cleared
    assert cleared["handle"] == "0", cleared
    assert cleared["accent"] == "0", cleared


def test_the_lora_field_sits_after_the_seed_it_belongs_to():
    """LoRA is scoped by the run the seed starts, so reading the pane top to bottom should meet
    the seed first — a pane that lists its groups the other way round puts weights above intent."""
    assert _first("image")["lora_after_seed"]


def test_the_detect_row_offers_every_kind_the_server_can_extract_for():
    """The row is the whole choice rather than a list to open, and taking a cell is what puts that
    kind — with the checkpoints behind it — on the request the extract will carry."""
    assert _run("image")["first"]["cm_kinds"] == ["Edges", "Line drawing", "Depth"]
    picked = _run("image", "--detect", "line")["detected"]
    assert picked["value"] == "lineart", picked
    assert picked["on"] == ["Line drawing"], picked
    assert picked["methods"] == ["skip-xl-lineart"], picked


def test_a_swap_can_be_stopped_only_while_the_checkpoints_are_fetching():
    """Fetching is the one part with a place to stop; the weights read has none, so no control is
    put there to answer a press with silence — the line says what is true instead."""
    swap = _run("image", "--swap")["swap"]
    assert swap["queued"]["cancel_disabled"] is True, swap["queued"]
    assert swap["fetching"]["cancel_disabled"] is False, swap["fetching"]
    assert swap["reading"]["cancel_disabled"] is True, swap["reading"]


def test_the_resident_line_says_what_the_model_is_for():
    """Under its name a model says what it does, what it weighs and which kind it is. The engine's
    own name — the thing that used to sit there — is not a fact anybody acts on."""
    shown = _run("image", "--models")["models"]
    assert shown["resident_sub"] == "edit · image · 23 GB · builtin", shown["resident_sub"]
    assert "an-image-engine" not in shown["resident_sub"], shown["resident_sub"]


def test_upscaling_a_result_resubmits_it_with_the_cleaning_asked():
    """The panel adds to the body that made the picture on the route that made it: refining an
    edit is still an edit, and nothing about the job is invented a second time."""
    report = _run("image", "--run", "--refine", "steps=8,denoise=0.3")
    assert report["refine_opened"] and report["refine_closed"], report
    assert report["refine_state"]["stage_actions"]["image"] == [
        "info", "full", "ref", "upscale", "download"], report["refine_state"]["stage_actions"]
    sent = report["refine_state"]["sent"]["/jobs/text2image"]
    assert sent["upscale"] is True and sent["refine_steps"] == 8, sent
    assert sent["refine_denoise"] == 0.3 and sent["width"] == 1024, sent


def test_the_pixel_half_alone_asks_the_route_that_only_runs_a_net():
    """A pixel pass is not a generation: ticked alone it takes the picture being shown, with a
    factor between 1 and the net's own scale, to the route that runs no model. Through the job route
    it would be paid for twice, in seconds and in a picture redrawn from the prompt."""
    report = _run("image", "--run", "--pixel", "model=RealESRGAN,factor=2")
    halves = report["pixel_halves"]
    assert halves["ends"] == ["1", "4"], f"the rail does not span the net's own scale: {halves}"
    assert halves["fields"]["steps"] and "Refine" in halves["fields"]["steps_why"], (
        f"a half that is not ticked left its boxes live: {halves['fields']}")
    assert halves["ticks"]["pixel"] and not halves["ticks"]["model"], halves["ticks"]
    posted = report["pixel_state"]["sent"]["/upscale"]
    assert posted["upscale_factor"] == 2 and posted["pixel_upscaler"] == "RealESRGAN", posted
    assert posted["image_b64"], "the shown bytes did not go with it"
    jobs = [one for one in report["pixel_state"]["sent"] if one.startswith("/jobs/")]
    assert jobs == ["/jobs/text2image"], f"it generated as well as upscaled: {jobs}"
    assert report["pixel_closed"], "the card stayed open over its own result"


def test_an_unticked_card_asks_nothing():
    """The one button means whatever is ticked, so with nothing ticked there is nothing to press:
    a card that silently ran the model's pass would be a surprise paid for in minutes."""
    opened = _run("image", "--run", "--pixel", "")
    assert not opened["pixel_halves"]["ticks"]["pixel"], opened["pixel_halves"]
    assert opened["pixel_halves"]["ask_disabled"], opened["pixel_halves"]
    assert "/upscale" not in opened["pixel_state"]["sent"], opened["pixel_state"]["sent"]


def test_both_ticks_make_one_job_and_no_room_for_a_factor():
    """Both halves are one request whose pass list ends in the net at its native scale; that route
    reads no factor, so the rail goes dead rather than moving a number nothing will honour."""
    report = _run("image", "--run", "--refine", "steps=6,model=RealESRGAN")
    halves = report["refine_state"]["refine_halves"]
    assert halves["rail_dead"], halves
    assert not halves["fields"]["steps"], f"the ticked half had its boxes disabled: {halves}"
    assert not halves["fields"]["net"], halves
    assert not halves["ask_disabled"], halves
    sent = report["refine_state"]["sent"]["/jobs/text2image"]
    assert sent["upscale"] is True and sent["refine_steps"] == 6, sent
    assert sent["pixel_upscaler"] == "RealESRGAN", sent
    assert "/upscale" not in report["refine_state"]["sent"], "it went twice, on two routes"


def test_the_model_half_is_offered_only_to_a_model_that_can_run_it():
    """`capabilities.upscale` is the latent pass the resident model can run now, or False for one it
    would have to fetch first. A tick for a pass the model does not have is an ask that ends in a
    refusal, and for video the pixel half never exists either — so the card has nothing to ask."""
    with_pass = _run("image", "--run", "--refine", "steps=4")
    assert not with_pass["refine_state"]["refine_halves"]["ticks"]["model_disabled"]
    sent = with_pass["refine_state"]["sent"]["/jobs/text2image"]
    assert sent["upscale"] is True and sent["refine_steps"] == 4, sent
    without = _run("video", "--run", "--refine", "steps=4")
    assert without["refine_state"]["refine_halves"]["ticks"]["model_disabled"], without["refine_state"]["refine_halves"]
    assert "/jobs/text2video" not in without["refine_state"]["sent"], without["refine_state"]["sent"]


def test_the_upscale_card_offers_the_nets_that_are_installed():
    """A card offering only the server's choice cannot be asked for the net that was installed
    for the job — and the card is rebuilt whenever the flows are, so the pool arrives with it."""
    report = _run("image", "--run", "--refine", "steps=1")
    assert report["refine_state"]["refine_halves"]["nets"] == ["RealESRGAN"], (
        report["refine_state"]["refine_halves"]["nets"])


def test_a_container_the_browser_cannot_play_says_so_and_still_gives_the_file():
    """The lossless master is a file to take away, not a failure of the run, and a player that
    stays black with no word on it reads as a broken generation either way."""
    refused = _run("video", "--clip", "mkv")["clip"]["clip_note"]
    assert refused["shown"], refused
    assert "Matroska" in refused["words"] and "Download" in refused["words"], refused
    worded = _run("video", "--clip", "mp4")["clip"]["worded"]
    assert worded == {"mp4": "", "webm": "", "mkv": "A browser cannot play Matroska"}, worded


def test_the_two_ends_of_a_clip_share_a_row():
    """Where a clip starts and where it ends is one decision asked twice, so the two slots belong
    side by side; two rows down the form push everything under them out of sight."""
    assert _first("video")["slot_pair"] == ["video_first_field", "video_last_field"]


def test_what_a_slot_holds_decides_what_the_run_is():
    """Nothing else says whether this is an edit, so the picture itself is the whole answer: in the
    slot it changes the route and the button's word, out of the slot both go back."""
    on = _run("image", "--attach", "refs", "--run")
    assert "/jobs/edit" in on["after_run"]["requests"], on["after_run"]["requests"]
    assert "image" in on["after_run"]["sent"]["/jobs/edit"], on["after_run"]["sent"]
    off = _run("image", "--attach", "refs", "--detach", "refs", "--run")
    assert off["detached"] == {"slot": "refs", "held": 0, "run_word": "Generate"}, off["detached"]
    assert "/jobs/edit" not in off["after_run"]["requests"], off["after_run"]["requests"]
    assert "image" not in off["after_run"]["sent"]["/jobs/text2image"], off["after_run"]["sent"]


def test_a_dragged_knob_repaints_the_accent_on_its_track():
    """The filled part of a track is a gradient painted from the value, so a drag that moves the
    thumb and leaves the paint behind leaves the row reading as though nothing had changed."""
    knob = _run("image", "--knob", "40")["knob"]
    assert knob["after_paint"] == "0.4", knob
    assert knob["before_paint"] != knob["after_paint"], knob


def test_the_lora_field_says_how_to_add_one_and_which_parts_the_model_takes():
    """The hint is on the control a person can see, and it names the key that commits; a model of
    two experts says so in its own shape instead of pretending to take a bare name."""
    image = _first("image")["lora_placeholder"]
    assert "style 0.8" in image and "Enter" in image, image
    video = _first("video")["lora_placeholder"]
    assert video.startswith("part: name"), video


def test_a_typed_lora_becomes_a_chip_and_the_wire_value_unchanged():
    """The chips are a view: what a run sends must be the line format the field always used, so a
    weight rides on its name's line and the names are separated by newlines, not commas."""
    report = _run("image", "--chips", "style,eyes 0.8")
    chips = report["after_chips"]
    assert chips["lora_chips"] == ["style", "eyes 0.8"], chips["lora_chips"]
    assert chips["lora_specs"] == "style\neyes 0.8", chips["lora_specs"]


def test_a_lora_for_a_part_this_model_lacks_stops_the_run():
    report = _run("image", "--lora", "dit_low: style:0.8", "--run")
    after = report["after_run"]
    assert "dit_low" in after["status"] and "takes dit" in after["status"], after["status"]
    sent = [one for one in after["requests"] if one.startswith("/jobs/")]
    assert sent == [], f"the refused line went out anyway: {sent}"


def test_a_lora_the_model_can_take_is_sent():
    report = _run("image", "--lora", "style:0.8", "--run")
    assert "/jobs/text2image" in report["after_run"]["requests"]


def test_the_low_expert_is_a_target_only_where_there_is_one():
    """The same line is legitimate for Wan 2.2's two experts and a mistake for a one-part
    model, and only the server knows which is loaded."""
    line = "dit_low: 80s_fantasy_v11_wan_low_100:0.8"
    two = _run("video", "--lora", line, "--run")
    assert "LoRA part" not in two["after_run"]["status"], two["after_run"]["status"]
    one = _run("image", "--lora", line, "--run")
    assert "takes dit" in one["after_run"]["status"], one["after_run"]["status"]


def test_a_page_that_has_not_asked_about_the_model_starts_no_lora_fight():
    """With nothing resident `/lora` answers 503, so 'dit' is a guess and must not refuse."""
    report = _run("image", "--empty", "--lora", "dit_low: style:0.8", "--run")
    assert "LoRA part" not in report["after_run"]["status"], report["after_run"]["status"]
    assert "Enter" in report["first"]["lora_placeholder"], report["first"]["lora_placeholder"]
