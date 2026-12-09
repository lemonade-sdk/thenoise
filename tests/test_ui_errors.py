"""The one place a refused request becomes the sentence the user reads.

Every POST and every job poll funnels through `errorMessage`, so a shape it cannot read
becomes `[object Object]` in the timer line — which is what a FastAPI schema refusal used
to be, because its `detail` is a list.
"""

import pathlib

HELPERS = (pathlib.Path(__file__).resolve().parent.parent
           / "thenoise" / "ui" / "js" / "helpers.js").read_text()


def _body():
    start = HELPERS.index("async function errorMessage(")
    return HELPERS[start:HELPERS.index("\n}", start)]


def test_a_schema_refusal_is_read_as_field_and_complaint():
    body = _body()
    assert "Array.isArray(detail)" in body
    assert "one.msg || one.type" in body
    # `loc` starts with which half of the exchange the field came from; the user sent no
    # such thing, and `references.0.media` is the answer to "which one?".
    assert "!== 'body'" in body
    assert "detail.map(" in body and "join('; ')" in body


def test_a_refusal_that_already_read_well_still_does():
    body = _body()
    assert "refused.error || refused.detail" in body      # {"error": "..."} and {"detail": "..."}
    assert "catch (e)" in body and "return text;" in body  # a proxy's plain-text 502
    assert "res.statusText" in body                       # a refusal with no body at all
