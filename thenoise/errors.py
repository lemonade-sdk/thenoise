"""Errors that outlive the request that raised them. No imports, so every layer can
name them: the adapters that raise, the runtime that recovers, the wire that answers.
"""
from __future__ import annotations


class ModelReloadNeeded(RuntimeError):
    """The loaded instance is in a state only rebuilding it from disk can clear.

    An out-of-memory LoRA switch is the case: layers merged, nothing recorded to undo
    them, so another request would blend the half-merge into its result.
    """


class NotInStore(Exception):
    """A load was asked for without a download, and the store does not hold every file.

    Not a ``ValueError``: the request was well-formed, this machine is only not ready for
    it, and the answer is the list of what is absent with the size each would cost.
    """


class MediumMismatch(Exception):
    """A request asked the resident model for another medium's work.

    Every medium's routes are mounted whatever is loaded, so the answer is a refusal that
    names the route to post to rather than a 404: the caller's URL is right and the
    server's model is not. Deliberately not a ``RuntimeError``, which the wire already
    answers as 503 for "nothing is loaded".
    """

    def __init__(self, model_name: str, asked: str, alternative: str):
        super().__init__(f"{model_name} does not serve {asked}; use {alternative}")
        self.asked = asked
        self.alternative = alternative
