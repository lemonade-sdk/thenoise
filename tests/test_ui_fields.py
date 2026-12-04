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
            "label": re.search(r"label: '([^']+)'", detail)[1].lower(),
            "tier": (re.search(r"tier: '([a-z]+)'", detail) or (None, "core"))[1],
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


_VIEWS = {"generate": "", "edit": "edit_", "video": "video_", "mesh": "mesh_"}
_TAIL = re.compile(r'<details class="collapse" data-pref="thenoise-fine-([a-z]+)">'
                   r'(.*?)</details>', re.S)


def _pane_html(prefix):
    """One pane's slice of the page, so a field cannot be counted in the wrong form."""
    html = _read("index.html")
    marks = [(m.start(), m.group(1))
             for m in re.finditer(r'<div class="view[^>]*id="view-([a-z]+)"', html)]
    for index, (start, view) in enumerate(marks):
        if _VIEWS.get(view) == prefix and view in _VIEWS:
            end = marks[index + 1][0] if index + 1 < len(marks) else len(html)
            return html[start:end]
    raise AssertionError(f"index.html has no pane for {prefix!r}")


def _tails(prefix):
    """The category tails one pane folds, by category."""
    return {m.group(1): m.group(2) for m in _TAIL.finditer(_pane_html(prefix))}


def test_a_fine_field_is_folded_into_its_own_category_tail():
    fields = _fields()
    for prefix, names in _panes().items():
        tails = _tails(prefix)
        for name in names:
            if fields[name]["tier"] != "fine":
                continue
            group = fields[name]["group"]
            assert f'id="{prefix + name}"' in tails.get(group, ""), (
                f"#{prefix + name} belongs to {group}'s tail but the markup does not fold "
                "it there")


def test_a_field_the_table_leaves_unfolded_is_left_unfolded():
    fields = _fields()
    for prefix, names in _panes().items():
        tails = _tails(prefix)
        for name in names:
            if fields[name]["tier"] == "fine":
                continue
            inside = [group for group, block in tails.items()
                      if f'id="{prefix + name}"' in block]
            assert not inside, (
                f"#{prefix + name} is {fields[name]['group']} asked outright, "
                f"yet sits in its {inside[0]} tail")


def test_a_pane_folds_only_a_category_that_has_something_to_fold():
    """An empty tail is an affordance that opens onto nothing."""
    fields = _fields()
    for prefix, names in _panes().items():
        asked = {fields[name]["group"] for name in names if fields[name]["tier"] == "fine"}
        assert set(_tails(prefix)) == asked, (
            f"{prefix or 'the still '}pane folds {sorted(set(_tails(prefix)))}, "
            f"the table marks fine in {sorted(asked)}")


def test_a_tail_names_where_its_note_goes():
    """The summary admits to what a closed tail holds; the table writes it into that span."""
    fields = _fields()
    for prefix, names in _panes().items():
        for group, block in _tails(prefix).items():
            assert f'id="{prefix}{group}_note"' in block, (
                f"{prefix}{group}'s tail has no #{prefix}{group}_note to write into")


def test_a_tail_advertises_exactly_what_it_holds():
    """A knob cannot be folded into a tail quietly: the summary names its tail's fields, in
    the pane's own words, which may shorten a phrase but not skip one."""
    fields = _fields()
    for prefix, names in _panes().items():
        html = _pane_html(prefix)
        for group, block in _tails(prefix).items():
            shown = re.search(r'<span class="hint">([^<]*)</span>', block)
            assert shown, f"{prefix}{group}'s tail says nothing about what it holds"
            parts = [part.strip().lower() for part in shown.group(1).split("\u00b7")]
            members = [fields[name]["label"] for name in names
                       if fields[name]["group"] == group and fields[name]["tier"] == "fine"
                       and f'id="{prefix + name}"' in html]
            assert len(parts) == len(members), (
                f"{prefix}{group}'s summary reads {parts} over {members}")
            for part in parts:
                assert any(one.endswith(part) for one in members), (
                    f"{prefix}{group}'s summary advertises {part!r}, its tail holds {members}")
            for one in members:
                assert any(one.endswith(part) for part in parts), (
                    f"{prefix}{group} folds {one!r}, its summary reads {parts}")


def test_the_markup_lays_a_panes_fields_out_in_the_order_the_table_names_them():
    fields = _fields()
    for prefix, names in _panes().items():
        html = _pane_html(prefix)
        place = {name: html.index(f'id="{prefix + name}"') for name in names}
        groups = []
        for name in names:
            if not groups or groups[-1] != fields[name]["group"]:
                groups.append(fields[name]["group"])
        laid_out = []
        for name in sorted(names, key=lambda name: place[name]):
            if not laid_out or laid_out[-1] != fields[name]["group"]:
                laid_out.append(fields[name]["group"])
        assert laid_out == groups, (
            f"{prefix or 'the still '}pane lays its categories out as {laid_out}, "
            f"the table names them {groups}")
        for group in groups:
            for fine in (False, True):
                tier = [n for n in names if fields[n]["group"] == group
                        and (fields[n]["tier"] == "fine") == fine]
                assert sorted(tier, key=lambda name: place[name]) == tier, (
                    f"the {group} category of {prefix or 'the still '}pane reads "
                    f"{sorted(tier, key=lambda name: place[name])}, not {tier}")


def test_the_table_is_loaded_before_the_scripts_that_read_it():
    scripts = re.findall(r'<script src="static/js/([a-z]+)\.js"', _read("index.html"))
    assert scripts[:2] == ["fields", "helpers"], scripts
