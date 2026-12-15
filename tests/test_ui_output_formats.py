"""The UI's output selectors answer with the containers the writers actually have.

The lists in fields.js and the mount boxes in index.html drift from the backend
tables silently — a pane without its box renders no selector and then refuses to
validate. These pin all three together.
"""
import re
from pathlib import Path

from thenoise.mesh.spec import OUTPUT_FORMATS as MESH_FORMATS
from thenoise.utils.png import IMAGE_ENCODERS
from thenoise.video.spec import OUTPUT_FORMATS as VIDEO_FORMATS

_UI = Path(__file__).resolve().parent.parent / "thenoise" / "ui"


def _fields() -> str:
    return (_UI / "js" / "fields.js").read_text(encoding="utf-8")


def _html() -> str:
    return (_UI / "index.html").read_text(encoding="utf-8")


def _array(source: str, key: str) -> list[str]:
    match = re.search(rf"{re.escape(key)}: \[([^\]]*)\]", source)
    assert match, f"fields.js names no options under {key}"
    return [one.strip().strip("'\"") for one in match[1].split(",")]


def _output_format_options() -> str:
    fields = _fields()
    return fields[fields.index("output_format:") :][:400]


def test_the_output_selector_offers_the_formats_the_writers_have():
    options = _output_format_options()
    assert _array(options, "default") == list(IMAGE_ENCODERS)
    assert _array(options, "video_") == list(VIDEO_FORMATS)
    assert _array(options, "mesh_") == list(MESH_FORMATS)


def test_every_pane_that_offers_a_container_asks_for_one():
    fields = _fields()
    panes = fields[fields.index("const PANES ="):]
    for prefix in ("''", "'edit_'", "'video_'", "'mesh_'"):
        match = re.search(rf"{prefix}: \[([^\]]*)\]", panes)
        assert match, f"fields.js names no pane {prefix}"
        assert "output_format" in match[1], f"pane {prefix} does not ask for the container"


def test_every_such_pane_mounts_a_box_for_the_output_group():
    html = _html()
    for prefix in ("", "edit_", "video_", "mesh_"):
        pane = re.search(rf'<aside[^>]*data-pane="{re.escape(prefix)}"[^>]*>(.*?)</aside>',
                         html, re.S)
        assert pane, f"index.html has no pane {prefix!r}"
        assert 'data-fields="output"' in pane[1], f"pane {prefix!r} mounts no output box"
