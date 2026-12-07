from __future__ import annotations

import logging
import multiprocessing
import threading
from typing import Callable

from ..extract import Mesh
from .chain import finish_mesh
from .options import MeshFinishOptions

MIN_FACES = 2_000_000
ACK_TIMEOUT = 30.0
START = multiprocessing.get_context("spawn")


class _Forward(logging.Handler):
    """This process's log records, sent over the pipe: a spawned child has none of the
    server's handlers, so a filter would otherwise report to nowhere."""

    def __init__(self, say: Callable[[tuple], None]) -> None:
        super().__init__()
        self.say = say

    def emit(self, record: logging.LogRecord) -> None:
        self.say(("log", record.levelno, record.getMessage(), record.name))


def _child(pipe, mesh: Mesh, options: MeshFinishOptions, budget: int) -> None:
    writes = threading.Lock()

    def say(message: tuple) -> None:
        with writes:
            pipe.send(message)

    forward = _Forward(say)
    ours = logging.getLogger("thenoise")
    ours.addHandler(forward)
    ours.setLevel(logging.INFO)
    quiet = threading.Event()

    def beat() -> None:
        while not quiet.wait(1.0):
            say(("beat",))

    pulse = threading.Thread(target=beat, daemon=True)
    pulse.start()
    try:
        finished = finish_mesh(mesh, options, lambda: None,
                               lambda stage, step=0, of=0: say(("stage", stage, step, of)),
                               budget)
        say(("mesh", finished.cpu()))
        pipe.poll(ACK_TIMEOUT)
    except Exception as error:
        say(("error", f"{type(error).__name__}: {error}"))
    finally:
        quiet.set()
        ours.removeHandler(forward)
        pipe.close()


def finish_apart(mesh: Mesh, options: MeshFinishOptions, check: Callable[[], None],
                 progress: Callable[..., None], budget: int = 0) -> Mesh:
    """``finish_mesh`` one process over, with its stage reports piped back."""
    parent, child = START.Pipe()
    run = START.Process(target=_child, args=(child, mesh.cpu(), options, budget),
                        name="thenoise-finish", daemon=True)
    run.start()
    child.close()
    try:
        while True:
            check()
            kind, *rest = parent.recv()
            if kind == "log":
                level, message, name = rest
                logging.getLogger(name).log(level, message)
            elif kind == "stage":
                progress(*rest)
            elif kind == "mesh":
                mesh = rest[0]
                parent.send(("ack",))
                return mesh
            elif kind != "beat":
                raise RuntimeError(rest[0])
    finally:
        if run.is_alive():
            run.terminate()
        run.join()
        parent.close()


def finish(mesh: Mesh, options: MeshFinishOptions, check: Callable[[], None],
           progress: Callable[..., None], budget: int = 0) -> Mesh:
    """What the request asked of the cut, in the other process once the cut is big."""
    if mesh.faces.shape[0] < MIN_FACES:
        return finish_mesh(mesh, options, check, progress, budget)
    return finish_apart(mesh, options, check, progress, budget)


__all__ = ["MIN_FACES", "finish", "finish_apart"]
