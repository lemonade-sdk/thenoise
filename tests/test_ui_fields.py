"""The form is one table: js/fields.js says what each request field is, and each pane names
the fields it asks. The page's markup and that table have to agree, or a knob silently stops
being sent."""

import os
import re

_UI_DIR = os.path.join(os.path.dirname(__file__), "..", "thenoise", "ui")
_PREFIXES = ("edit_", "video_", "mesh_")


def _read(*parts):
    with open(os.path.join(_UI_DIR, *parts), encoding="utf-8") as f:
        return f.read()


def _object_body(declaration, source):
    """The inside of a top-level object literal, brace-matched rather than line-picked."""
    start = source.index(declaration) + len(declaration)
    depth = 0
    for offset in range(start - 1, len(source)):
        if source[offset] == "{":
            depth += 1
        elif source[offset] == "}":
            depth -= 1
            if depth == 0:
                return source[start:offset]
    raise AssertionError(f"{declaration} never closes")


def _fields():
    body = _object_body("const FIELDS = {", _read("js", "fields.js"))
    found = {}
    for name, detail in re.findall(r"^  ([a-z_]+): \{(.*?)\},?$", body, re.S | re.M):
        bound = re.search(r"check: ([A-Z]+)", detail)
        found[name] = {
            "group": re.search(r"group: '([a-z_]+)'", detail)[1],
            "kind": re.search(r"kind: '([a-z]+)'", detail)[1],
            "check": bound.group(1) if bound else None,
        }
    return found


def _bounds():
    limits = {}
    for name, body in re.findall(r"^const ([A-Z]+) = \{([^}\n]*)\};$",
                                 _read("js", "fields.js"), re.M):
        limits[name] = {
            word: (re.search(rf"{word}: ([\d.]+)", body) or (None, None))[1]
            for word in ("min", "max")
        }
    return limits


def _panes():
    body = _object_body("const PANES = {", _read("js", "fields.js"))
    return {
        prefix: re.findall(r"'([a-z_]+)'", listed)
        for prefix, listed in re.findall(r"^\s*'([a-z_]*)': \[(.*?)\],", body, re.S | re.M)
    }


def _controls():
    """Every control the page has, by id, with the tag that declares it."""
    controls = {}
    for tag in re.findall(r"<(?:input|select|textarea)\b[^>]*>", _read("index.html")):
        found = re.search(r'\bid="([^"]+)"', tag)
        if found:
            controls[found.group(1)] = tag
    return controls


def test_every_field_a_pane_asks_for_has_a_control_to_read():
    controls = _controls()
    for prefix, names in _panes().items():
        missing = [name for name in names if prefix + name not in controls]
        assert not missing, f"{prefix or 'the still'} pane asks for {missing}, " \
                            "which its markup has no control for"


def test_no_pane_holds_a_control_the_table_does_not_ask_for():
    """An input nothing collects is a knob that does nothing, and it looks exactly like one
    that does."""
    fields, controls = _fields(), _controls()
    for control_id in controls:
        prefix = next((p for p in _PREFIXES if control_id.startswith(p)), "")
        name = control_id[len(prefix):]
        if name in fields:
            assert name in _panes()[prefix], (
                f"#{control_id} is a declared field that "
                f"{prefix or 'the still '}pane does not ask for"
            )


def test_every_declared_field_is_asked_for():
    asked = {name for names in _panes().values() for name in names}
    unused = set(_fields()) - asked
    assert not unused, f"declared and asked by nobody: {sorted(unused)}"


def test_a_panes_categories_arrive_in_one_block_each():
    """A category is laid out as one block, so its fields cannot be split by another's."""
    fields = _fields()
    for prefix, names in _panes().items():
        seen, last = set(), None
        for name in names:
            group = fields[name]["group"]
            if group != last:
                assert group not in seen, f"{prefix or 'the still '}pane breaks " \
                                          f"the {group} category in two"
                seen.add(group)
                last = group


def test_a_refusal_says_what_the_control_itself_allows():
    """The input's own min/max and the bound behind the refusal sentence are one number."""
    fields, limits, controls = _fields(), _bounds(), _controls()
    for prefix, names in _panes().items():
        for name in names:
            bound = limits.get(fields[name]["check"] or "")
            control = controls.get(prefix + name, "")
            for word in ("min", "max"):
                typed = re.search(rf'{word}="([^"]+)"', control)
                if typed and bound[word] is not None:
                    assert typed.group(1) == bound[word], (
                        f"#{prefix + name} accepts {word}={typed.group(1)} "
                        f"while its refusal says {bound[word]}"
                    )


def test_the_table_is_loaded_before_the_scripts_that_read_it():
    scripts = re.findall(r'<script src="static/js/([a-z]+)\.js"', _read("index.html"))
    assert scripts[:2] == ["fields", "helpers"], scripts
