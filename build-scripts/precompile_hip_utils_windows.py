"""Compile Triton's HIP launch glue for the portable Windows bundle.

triton-windows builds ``hip_utils`` — the CPython shim over the HIP driver
that its AMD backend builds at the first kernel launch — with the ROCm
wheel's clang-cl. HIP's headers pull in windows.h, so that build fails on a
machine without an MSVC + Windows SDK install, which is exactly the machine
the portable bundle is meant to run on.

This script performs that one build on the CI box (which has the VC
toolchain), through triton-windows' own machinery so the flags, includes and
libraries match a runtime build, then:

  * drops the result next to ``driver.py`` as ``hip_utils_prebuilt.pyd``, and
  * patches ``HIPUtils.__init__`` to load that file when present, falling
    back to the runtime JIT when it is not.

The HIP runtime path baked into the source is the bare ``amdhip64.dll``:
LoadLibraryA prefers the copy torch has already loaded and otherwise
resolves through PATH, which thenoise.bat and the Lemonade launcher fill
with the bundle's ROCm directories. Kernel compilation needs none of this —
the AMD backend compiles inside libtriton.pyd — and stays at runtime.

Run with the BUNDLE's interpreter (the .pyd links against that CPython),
after importing a Visual Studio developer shell so triton finds the
toolchain the way a user with MSVC would.
"""
import ast
import ctypes
import os
import shutil
import sys
from pathlib import Path

import triton
from triton.backends import amd
from triton.backends.amd import driver
from triton.runtime import build as tbuild

PREBUILT = "hip_utils_prebuilt.pyd"
MARKER = "/*py_libhip_search_path*/"
LOAD_CALL = ('mod = compile_module_from_src(src=src, name="hip_utils", '
             "include_dirs=include_dirs)")
PATCHED = (
    "_pso = os.path.join(dirname, {name!r})\n"
    "        if os.path.exists(_pso):\n"
    "            import importlib.util as _ilu\n"
    '            _sp = _ilu.spec_from_file_location("hip_utils", _pso)\n'
    "            mod = _ilu.module_from_spec(_sp)\n"
    "            _sp.loader.exec_module(mod)\n"
    "        else:\n"
    "            {load}").format(name=PREBUILT, load=LOAD_CALL)


def main() -> int:
    if os.name != "nt":
        print("this precompile is for the Windows bundle; use build_portable.sh elsewhere")
        return 1
    amd_dir = Path(amd.__file__).resolve().parent
    driver_py = amd_dir / "driver.py"
    src = (amd_dir / "driver.c").read_text(encoding="utf-8")
    if MARKER not in src:
        print("hip_utils: the search-path marker moved out of driver.c; not prebuilding")
        return 1
    text = driver_py.read_text(encoding="utf-8")
    if PREBUILT in text:
        if text.count(LOAD_CALL) == 1 and (amd_dir / PREBUILT).exists():
            print("hip_utils: already prebuilt and patched")
            return 0
        print("hip_utils: driver.py names the prebuilt module but does not match this build")
        return 1
    if text.count(LOAD_CALL) != 1:
        print("hip_utils: the hip_utils build call is not where this script expects it")
        return 1

    print(f"hip_utils: triton {triton.__version__}, compiler {tbuild._find_compiler('c')}")
    built = tbuild.compile_so_from_src(src=src.replace(MARKER, "amdhip64.dll", 1),
                                       name="hip_utils",
                                       include_dirs=driver.include_dirs)

    # PyInit_hip_utils opens the HIP runtime, and this build box has no AMD
    # GPU: resolving the .pyd's own import table is all the proof available
    # here. Execution — driver version, symbol table, kernel launches — is
    # the qualification box's job (build-scripts/triton_smoke.py).
    try:
        ctypes.WinDLL(built)
    except OSError as exc:
        print(f"hip_utils: the built module does not resolve: {exc}")
        return 1

    shutil.copyfile(built, amd_dir / PREBUILT)
    driver_py.write_text(text.replace(LOAD_CALL, PATCHED, 1), encoding="utf-8")
    ast.parse(driver_py.read_text(encoding="utf-8"))
    print(f"hip_utils: prebuilt into the bundle ({(amd_dir / PREBUILT).stat().st_size} bytes), "
          "driver.py patched to load it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
