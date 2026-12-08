#!/usr/bin/env python3
"""Which compilers a compiled generation will reach for, and whose they are.

The POSIX launcher points CC at the clang the bundle ships and the Windows one cannot,
so a compiled run on Windows may be using a compiler the machine happens to have. That
is the difference between a bundle that runs anywhere and one that runs on build
machines, and nothing else in the log says which it was.

Report only: it exits 0 whatever happens, because qualification has to decide on the
generation, not on this.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys

TOOLS = ("cl", "clang", "clang-cl", "gcc", "g++", "hipcc", "nvcc", "ptxas", "tcc",
         "lld", "ld.lld", "link", "xcrun")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True,
                    help="bundle root, to say which of the tools found belongs to it")
    root = os.path.realpath(ap.parse_args().root) + os.sep

    def tag(path: str | None) -> str:
        if not path:
            return ""
        return "[bundle]" if os.path.realpath(path).startswith(root) else "[host]"

    def knob(value):
        """An inductor knob's (conda_default, default) pair, or a bare value."""
        if isinstance(value, (tuple, list)):
            return next((one for one in reversed(list(value)) if one), None)
        return value

    print(f"toolchain report (bundle root {root.rstrip(os.sep)})")
    import torch
    print(f"  torch {torch.__version__}")
    try:
        import triton
        print(f"  triton {triton.__version__}  target "
              f"{triton.runtime.driver.active.get_current_target()}")
    except Exception as problem:                       # noqa: BLE001 - report, never fail
        triton = None
        print(f"  triton: {type(problem).__name__}: {problem}")

    from torch._inductor import config as inductor
    wanted = [("inductor cpp.cxx", knob(inductor.cpp.cxx)),
              ("inductor cuda.cuda_cxx", knob(inductor.cuda.cuda_cxx))]
    if triton is not None:
        wanted.append(("triton build.cc", knob(triton.knobs.build.cc)))
    for label, value in wanted:
        found = shutil.which(value) if value else None
        print(f"  {label:24s} {value or '(unset)'}  {tag(found)}"
              + (f" -> {found}" if found else "  (not on PATH)"))

    print("  compilers on PATH:")
    for tool in TOOLS:
        found = shutil.which(tool)
        if found:
            print(f"    {tool:10s} {found} {tag(found)}")

    if triton is not None:
        print("  tools inside triton's backends:")
        for back in triton.knobs.build.backend_dirs or ():
            for exe in sorted(glob.glob(os.path.join(back, "bin", "*"))):
                print(f"    {exe}")

    print("  from the environment:")
    for var in ("CC", "CXX", "CUDACXX", "INCLUDE", "LIB", "TORCHDYNAMO_DISABLE",
                "TORCHINDUCTOR_CPP_COMPILES"):
        if var in os.environ:
            print(f"    {var}={os.environ[var][:110]}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as problem:                       # noqa: BLE001 - report, never fail
        print(f"toolchain report unavailable: {type(problem).__name__}: {problem}")
        sys.exit(0)
