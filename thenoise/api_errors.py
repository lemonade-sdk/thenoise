"""The error envelopes this server answers with.

A route answers a refusal in the format it speaks: one that hands back bytes answers with
the reason as plain text, the job API answers with `{"error": ...}`. The status code
carries the class of the failure either way.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from fastapi import Response
from fastapi.responses import JSONResponse

from .errors import MediumMismatch, NotInStore

logger = logging.getLogger(__name__)

#: The request the resident model cannot make at all. A synchronous route answers this and
#: nothing else: a ``RuntimeError`` there is the backend's own, and stays a 500.
WRONG_MEDIUM: dict[type[Exception], int] = {MediumMismatch: 409}

#: What a queued submission answers when the fault is nobody's: the wrong medium says
#: which medium is loaded, a full queue says come back, nothing loaded says so.
REFUSALS: dict[type[Exception], int] = {**WRONG_MEDIUM, OverflowError: 429,
                                        RuntimeError: 503}

#: Loading a model: what a submission refuses, plus a store that is missing the files.
#: That is a conflict with this machine rather than a badly-formed request, and the body
#: lists every absent checkpoint.
MODEL_LOAD: dict[type[Exception], int] = {**REFUSALS, NotInStore: 409}


def error(status_code: int, reason: str) -> Response:
    return Response(status_code=status_code, content=reason, media_type="text/plain")


def json_error(status_code: int, reason: str) -> Response:
    return JSONResponse({"error": reason}, status_code=status_code)


def guarded(failure: str, action: Callable[[], Any], present: Callable[[Any], Any], *,
            envelope: Callable[[int, str], Response],
            statuses: dict[type[Exception], int] | None = None) -> Any:
    """Run one request, answering with what ``present`` makes of the result or with a failure.

    ``ValueError`` is the request's fault: 400 echoing the reason. A refusal that carries
    an ``http_status`` answers with it, because its own vocabulary is finer than an
    exception type. A type named in ``statuses`` answers with the status it names.
    Anything else is 500 and logged.
    """
    try:
        return present(action())
    except ValueError as e:
        return envelope(400, str(e))
    except Exception as e:
        if (status := getattr(e, "http_status", None)):
            return envelope(status, str(e))
        for kind, status in (statuses or {}).items():
            if isinstance(e, kind):
                return envelope(status, str(e))
        logger.exception("%s failed", failure)
        return envelope(500, f"{failure} failed: {e}")
