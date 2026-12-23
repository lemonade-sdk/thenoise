#!/usr/bin/env python3
"""Package Triton's native helper as a wheel, so that using Triton needs no C compiler.

On first use Triton compiles a small C extension that talks to the GPU driver:
`hip_utils` on AMD, `cuda_utils` on NVIDIA. A bundle brings the compiled file or a
compiler. An environment that an installer builds from wheels gets the compiled file
from this wheel, through Triton's own hook for cache lookups:

    TRITON_CACHE_MANAGER=thenoise_triton_helper:CacheManager

On Linux release_manifest.py compiles the helper with gcc. On Windows that takes Visual
C++ and two fixes to Triton's driver.c, which precompile_hip_utils_windows.py applies
for the bundle. Run with a Windows bundle's interpreter, this script packs that file:

    python.exe triton_helper.py OUT_DIR
"""
import base64
import hashlib
import importlib.metadata
import importlib.util
import os
import re
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from pathlib import Path

PACKAGE = "thenoise_triton_helper"
CACHE_MANAGER = f"{PACKAGE}:CacheManager"
HELPERS = {"amd": "hip_utils", "nvidia": "cuda_utils"}
HIP_PATH = "/*py_libhip_search_path*/"
CUDA_DRIVER = "libcuda.so.1"

MODULE = '''\
"""Triton's native helper, prebuilt. See build-scripts/triton_helper.py in TheNoise."""

import os

from triton.runtime.cache import FileCacheManager


class CacheManager(FileCacheManager):
    def get_file(self, filename):
        if filename.split(".")[0] in ("hip_utils", "cuda_utils"):
            prebuilt = os.path.join(os.path.dirname(__file__), filename)
            if os.path.exists(prebuilt):
                return prebuilt
        return super().get_file(filename)
'''


def write_wheel(out: Path, triton: str, version: str, tag: str, helper: str,
                binary: bytes, license_text: bytes | None) -> Path:
    """The helper wheel for one Triton build; `helper` is the file name Triton asks for."""
    info = f"{PACKAGE}-{version}.dist-info"
    members = {
        f"{PACKAGE}/__init__.py": MODULE.encode(),
        f"{PACKAGE}/{helper}": binary,
        f"{info}/METADATA": (
            f"Metadata-Version: 2.4\nName: {PACKAGE.replace('_', '-')}\nVersion: {version}\n"
            "Summary: Triton's native helper, prebuilt for TheNoise environments\n"
            f"License-Expression: MIT\nRequires-Dist: {triton}=={version}\n"
        ).encode(),
        f"{info}/WHEEL": (
            f"Wheel-Version: 1.0\nGenerator: {PACKAGE}\nRoot-Is-Purelib: false\nTag: {tag}\n"
        ).encode(),
    }
    if license_text:
        members[f"{info}/licenses/LICENSE.triton"] = license_text
    record = ""
    for name, data in members.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
        record += f"{name},sha256={digest.decode()},{len(data)}\n"
    members[f"{info}/RECORD"] = f"{record}{info}/RECORD,,\n".encode()
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{PACKAGE}-{version}-{tag}.whl"
    with zipfile.ZipFile(path, "w") as wheel:
        for name, data in members.items():
            # ZipInfo's fixed date: the same input gives the same wheel.
            wheel.writestr(zipfile.ZipInfo(name), data, zipfile.ZIP_DEFLATED)
    return path


def compile_linux(triton_wheel: Path, backend: str, interpreter: str, out: Path,
                  hip_soname: str | None = None) -> Path:
    """Compile the helper from a Triton wheel with the command Triton itself uses."""
    include, suffix, abi = subprocess.run(
        [interpreter, "-I", "-c",
         "import sys, sysconfig as s; print(s.get_path('include'), "
         "s.get_config_var('EXT_SUFFIX'), 'cp%d%d' % sys.version_info[:2], sep='\\n')"],
        check=True, capture_output=True, text=True).stdout.split("\n")[:3]
    root = f"triton/backends/{backend}/"
    with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(triton_wheel) as wheel:
        names = wheel.namelist()
        for name in names:
            if name.startswith(root + "include/"):
                wheel.extract(name, temp)
        source = wheel.read(root + "driver.c").decode()
        if backend == "amd":
            if HIP_PATH not in source or not hip_soname:
                raise RuntimeError(f"{triton_wheel.name}: cannot set the HIP library in driver.c")
            # The bare name is enough: torch has loaded the library by then.
            source = source.replace(HIP_PATH, hip_soname, 1)
        driver, built = Path(temp, "driver.c"), Path(temp, HELPERS[backend] + suffix)
        driver.write_text(source)
        compiler, libraries = os.environ.get("CC", "gcc"), []
        if backend == "nvidia":
            # cuda_utils calls the driver library directly, so it has to name it as a
            # dependency. An empty library of that name is enough to link against: the
            # build machine has no NVIDIA driver.
            subprocess.run([compiler, "-shared", "-nostdlib", "-x", "c", os.devnull,
                            f"-Wl,-soname,{CUDA_DRIVER}", "-o", f"{temp}/{CUDA_DRIVER}"],
                           check=True)
            libraries = ["-Wl,--no-as-needed", f"-L{temp}", f"-l:{CUDA_DRIVER}"]
        subprocess.run(
            [compiler, str(driver), "-O3", "-shared", "-fPIC", "-Wno-psabi",
             "-s", "-o", str(built), f"-I{temp}/{root}include", f"-I{include}",
             # assert() embeds source paths, which differ on every build machine.
             f"-ffile-prefix-map={temp}=.", f"-ffile-prefix-map={include}=python", *libraries],
            check=True)
        licenses = [n for n in names if re.search(r"\.dist-info/(licenses/)?LICENSE$", n)]
        return write_wheel(out, "triton", triton_wheel.name.split("-")[1],
                           f"{abi}-{abi}-linux_x86_64", built.name, built.read_bytes(),
                           wheel.read(licenses[0]) if licenses else None)


def pack_windows_bundle(out: Path) -> Path:
    """Pack the helper precompile_hip_utils_windows.py left in the bundle that runs this."""
    root = Path(importlib.util.find_spec("triton").submodule_search_locations[0])
    prebuilt = root / "backends" / "amd" / "hip_utils_prebuilt.pyd"
    if not prebuilt.exists():
        raise FileNotFoundError(f"{prebuilt}: the bundle has no prebuilt hip_utils")
    triton = importlib.metadata.distribution("triton-windows")
    licenses = [f for f in triton.files or [] if f.name == "LICENSE" and ".dist-info" in str(f)]
    abi = "cp%d%d" % sys.version_info[:2]
    return write_wheel(out, "triton-windows", triton.version, f"{abi}-{abi}-win_amd64",
                       "hip_utils" + sysconfig.get_config_var("EXT_SUFFIX"),
                       prebuilt.read_bytes(),
                       licenses[0].locate().read_bytes() if licenses else None)


if __name__ == "__main__":
    if len(sys.argv) != 2 or os.name != "nt":
        sys.exit(__doc__)
    print(pack_windows_bundle(Path(sys.argv[1])))
