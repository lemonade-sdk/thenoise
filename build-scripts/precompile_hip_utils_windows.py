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

A runtime build bakes an absolute HIP-runtime path (rocm_sdk resolves it),
but the bundle relocates, so what this build can bake is the base name.
LoadLibraryA then binds to the copy torch has already loaded (matched by
base name, whatever directory torch pulled it from) and otherwise finds it
on the PATH that thenoise.bat and the Lemonade launcher fill with the
bundle's ROCm directories. The name must be the SONAME the bundle actually
ships — ``amdhip64_7.dll``, not a bare ``amdhip64.dll``, which exists on
nothing and would fail the load the way an absolute CI path would. A
path-less name also needs one fix to triton's Windows dlopen shim, which
takes the base name with ``strrchr(filename, '\\\\') + 1``: NULL+1 for a bare
name, and ``GetModuleHandleA`` faults. The substitution below teaches it the
path-less case; ALM then binds the copy torch already loaded, or the
LoadLibraryA below it finds the DLL on the launcher's PATH.

Kernel compilation needs none of this — the AMD backend compiles inside
libtriton.pyd — and stays at runtime.

Run with the BUNDLE's interpreter (the .pyd links against that CPython),
after importing a Visual Studio developer shell so triton finds the
toolchain the way a user with MSVC would.
"""
import ast
import ctypes
import os
import shutil
import sys
import sysconfig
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
# driver.c leaves `lib` uninitialized; when every dlopen fails, `if (!lib)`
# passes on garbage and the module AVs inside GetProcAddress at import,
# hiding the clean "cannot open" error behind an access violation.
UNINIT_LIB = "  void *lib;"
# And the Windows dlopen shim dereferences NULL+1 on a path-less filename,
# so the baked bare name would fault in GetModuleHandleA before ever
# reaching LoadLibraryA.
BARENAME = r"const char *basename = strrchr(filename, '\\') + 1;"
BARENAME_FIX = ("const char *_tn_bs = strrchr(filename, '\\\\');\n"
                "  const char *basename = _tn_bs ? _tn_bs + 1 : filename;")


def hip_runtime_dll() -> str:
    """The base name of the HIP runtime DLL this bundle ships.

    Same source of truth as driver.py's runtime lookup, reduced to the
    file name; the globs only stand in for a bundle without rocm_sdk.
    """
    try:
        import rocm_sdk
        return Path(str(rocm_sdk.find_libraries("amdhip64")[0])).name
    except Exception:
        pass
    platlib = Path(sysconfig.get_path("platlib"))
    for sub in ("_rocm_sdk_core/bin", "torch/lib"):
        found = sorted(platlib.glob(sub + "/amdhip64*.dll"))
        if found:
            return found[0].name
    raise FileNotFoundError("no amdhip64*.dll in the bundle")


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

    try:
        dll_name = hip_runtime_dll()
    except FileNotFoundError as exc:
        print(f"hip_utils: {exc}; cannot bake a resolvable runtime name")
        return 1
    src = src.replace(MARKER, dll_name, 1)
    if src.count(UNINIT_LIB) == 1:
        src = src.replace(UNINIT_LIB, "  void *lib = NULL;", 1)
    else:
        print("hip_utils: note: the lib initialization fix did not apply; "
              "a failed runtime load will crash instead of erroring")
    if src.count(BARENAME) == 1:
        src = src.replace(BARENAME, BARENAME_FIX, 1)
    else:
        print("hip_utils: the dlopen shim's base-name line is not where this "
              "script expects it; a path-less runtime name would crash")
        return 1

    print(f"hip_utils: triton {triton.__version__}, compiler {tbuild._find_compiler('c')}, "
          f"runtime {dll_name}")
    built = tbuild.compile_so_from_src(src=src, name="hip_utils",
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
