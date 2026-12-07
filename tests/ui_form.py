"""Reading the form's two halves without a browser: what ``js/fields.js`` describes, and
where ``index.html`` asks for it. The tests that hold the halves together live next door."""

import os
import re

from thenoise.api import _UI_DIR


def read(*parts):
    with open(os.path.join(_UI_DIR, *parts), encoding="utf-8") as f:
        return f.read()


def table_source():
    return read("js", "fields.js")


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


def fields():
    """One entry per request field: what it is asked with, which category it belongs to, and
    whether the category shows it outright or folds it away."""
    body = _object_body("const FIELDS = {", table_source())
    found = {}
    for name, detail in re.findall(r"^  ([a-z_]+): \{(.*?)\},?$", body, re.S | re.M):
        found[name] = {
            "group": re.search(r"group: '([a-z_]+)'", detail)[1],
            "kind": re.search(r"kind: '([a-z]+)'", detail)[1],
            "tier": (re.search(r"tier: '([a-z]+)'", detail) or (None, "core"))[1],
            "swap": "swap: true" in detail,
            "readout": (re.search(r"readout: '([a-z_]+)'", detail) or (None, None))[1],
        }
    return found


def rungs(name):
    """The shortcut words a field offers, and the ratio of the model's figure each is."""
    detail = field_detail(name)
    if "rungs:" not in detail:
        return []
    block = detail[detail.index("rungs:"):]
    block = block[:block.rindex("]]") + 2]
    return [(word, float(ratio)) for word, ratio
            in re.findall(r"\['([^']+)', ([0-9.]+)\]", block)]


def fields_with_rungs():
    return [name for name in fields() if rungs(name)]


def field_detail(name):
    body = _object_body("const FIELDS = {", table_source())
    return re.search(rf"^  {name}: \{{(.*?)\}},?$", body, re.S | re.M)[1]


def menu_names(name):
    """What the table itself lists for a menu field, by pane prefix. Everything else a menu
    holds is the server's to fill."""
    detail = field_detail(name)
    block = detail[detail.index("options:"):] if "options:" in detail else ""
    return {prefix: re.findall(r"'([a-z0-9_]+)'", items)
            for prefix, items in re.findall(r"([a-z_]*): \[([^\]]*)\]", block)}


def panes():
    """What each form asks, by sidebar prefix: '' being the still."""
    body = _object_body("const PANES = {", table_source())
    return {
        prefix: re.findall(r"'([a-z_]+)'", listed)
        for prefix, listed in re.findall(r"^\s*'([a-z_]*)': \[(.*?)\],", body, re.S | re.M)
    }


def categories(names, table=None):
    """The categories of one pane, in the order that pane names them."""
    table = table or fields()
    seen = []
    for name in names:
        group = table[name]["group"]
        if group not in seen:
            seen.append(group)
    return seen


def holds(names, group, tier, table=None):
    """Whether that category of that pane has a field asked outright (`core`) or folded
    away (`fine`)."""
    table = table or fields()
    return any(table[name]["group"] == group and (table[name]["tier"] == "fine")
               is (tier == "fine") for name in names)


def scripts():
    """Every UI script, by name: they share one global scope, loaded in index.html's order."""
    return {name: read("js", name)
            for name in sorted(os.listdir(os.path.join(_UI_DIR, "js")))
            if name.endswith(".js")}


def page():
    return read("index.html")


def pane_html(prefix):
    """One pane's slice of the page, so a category cannot be counted in the wrong form."""
    text = page()
    start = text.index(f'<aside class="sidebar" data-pane="{prefix}">')
    return text[start:text.index("</aside>", start)]


def mounts(prefix):
    """Where the page asks for a category, in the order it asks: ``("group", kind)``."""
    found = []
    pattern = r'<div\b[^>]*\bdata-(?:fields|tail)="[a-z_]+"[^>]*></div>'
    for tag in re.findall(pattern, pane_html(prefix)):
        for kind, attr in (("fields", "data-fields"), ("tail", "data-tail")):
            named = re.search(rf'{attr}="([a-z_]+)"', tag)
            if named:
                found.append((named[1], kind))
    return found


def page_ids():
    """Every id the browser ends up with: what index.html writes, plus what the table builds
    into the places the page left for it."""
    ids = set(re.findall(r'\bid="([^"]+)"', page()))
    table = fields()
    for prefix, names in panes().items():
        for name in names:
            ids.add(prefix + name)
            ids.add(f"{prefix}{name}_field")
            if table[name]["kind"] == "lora":
                ids.add(prefix + "lora_ac")
            if table[name]["swap"]:
                ids.add(prefix + "swap")
            if table[name]["readout"]:
                ids.add(prefix + table[name]["readout"])
        for group in categories(names, table):
            if holds(names, group, "fine", table):
                ids.add(f"{prefix}{group}_note")
    return ids
