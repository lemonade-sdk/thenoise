"""build-scripts/release_manifest.py and triton_helper.py, without network."""
import importlib.machinery
import json
import os
import shutil
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "build-scripts"
sys.path.insert(0, str(SCRIPTS))

import release_manifest as rm  # noqa: E402
import triton_helper  # noqa: E402


@pytest.mark.parametrize("name", rm.BUILDS)
def test_pins_come_from_the_build_scripts(name):
    pins = rm.script_pins(rm.BUILDS[name])
    text = (SCRIPTS / rm.BUILDS[name].script).read_text(encoding="utf-8")
    torch, torchvision = (requirement.split("==")[1] for requirement in pins["torch"])
    assert all(value in text for value in (pins["python"], pins["index"], torch, torchvision))
    assert pins["python"].count(".") == 2
    assert ("rocm" in torch) == name.startswith("rocm")
    comfy = pins["others"][0]
    assert comfy.startswith("comfy-kitchen")
    assert ("rocm" in comfy) == name.startswith("rocm")
    if name.startswith("rocm"):
        assert ("win_amd64" in comfy) == ("windows" in name)
    assert any(r.startswith("triton-windows<") for r in pins["others"]) == ("windows" in name)


def test_both_systems_install_the_same_versions():
    for backend in ("rocm", "cuda"):
        linux, windows = (rm.script_pins(rm.BUILDS[f"{backend}-{system}-x86_64"])
                          for system in ("linux", "windows"))
        for key in ("python", "index", "torch"):
            assert linux[key] == windows[key]


def test_launcher_settings():
    rocm = rm.launcher_settings(rm.BUILDS["rocm-linux-x86_64"])
    assert rocm == {"env": {
        "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "1", "MIOPEN_FIND_MODE": "FAST",
        "TRITON_DEFAULT_FP_FUSION": "1",
        "TRITON_CACHE_MANAGER": "thenoise_triton_helper:CacheManager"}}
    windows = rm.launcher_settings(rm.BUILDS["rocm-windows-x86_64"])
    assert windows["env"] == rocm["env"]
    assert windows["library_dirs"][0] == "_rocm_sdk_core/bin"
    assert {"torch/lib", "_rocm_sdk_core/lib/llvm/lib", "."} <= set(windows["library_dirs"])
    cuda = rm.launcher_settings(rm.BUILDS["cuda-linux-x86_64"])
    assert cuda == {"env": {"TRITON_CACHE_MANAGER": "thenoise_triton_helper:CacheManager"}}
    assert rm.launcher_settings(rm.BUILDS["cuda-windows-x86_64"]) == {
        "env": {}, "library_dirs": ["torch/lib", "."]}


@pytest.mark.parametrize("launcher, line", [
    ("thenoise-launcher", 'export NEW_SETTING="$ROOT/somewhere"'),
    ("thenoise-launcher.bat", 'set "NEW_SETTING=%ROOT%somewhere"'),
])
def test_a_launcher_setting_that_depends_on_the_bundle_stops_the_manifest(
        tmp_path, monkeypatch, launcher, line):
    text = (SCRIPTS / launcher).read_text(encoding="utf-8")
    (tmp_path / launcher).write_text(f"{text}\n{line}\n", encoding="utf-8")
    monkeypatch.setattr(rm, "SCRIPTS", tmp_path)
    with pytest.raises(rm.ManifestError, match="NEW_SETTING"):
        rm.launcher_settings(rm.Build("build_portable.ps1" if launcher.endswith(".bat")
                                      else "build_portable.sh", launcher))


def test_a_renamed_pin_stops_the_manifest(tmp_path, monkeypatch):
    text = (SCRIPTS / "build_portable.sh").read_text(encoding="utf-8")
    (tmp_path / "build_portable.sh").write_text(text.replace("TORCH_VER=", "TORCH="))
    monkeypatch.setattr(rm, "SCRIPTS", tmp_path)
    with pytest.raises(rm.ManifestError, match="TORCH_VER"):
        rm.script_pins(rm.BUILDS["rocm-linux-x86_64"])


class Page:
    def __init__(self, url, *names):
        self.url = url
        self.body = "".join(f'<a href="{name}">x</a>' for name in names).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def test_index_lookup_takes_the_one_wheel_for_the_target(monkeypatch):
    base = "https://index.example/moved/torch/"
    names = [f"torch-{version}%2Brocm10-{tag}.whl"
             for version in ("2.14.0", "2.15.0")
             for tag in ("cp314-cp314-linux_x86_64", "cp314-cp314t-linux_x86_64",
                         "cp313-cp313-linux_x86_64", "cp314-cp314-win_amd64")]
    monkeypatch.setattr(rm.urllib.request, "urlopen", lambda *a, **k: Page(base, *names))

    def find(windows):
        return rm.in_index("https://index.example", "torch", "2.14.0+rocm10", windows, "cp314")

    assert find(False) == (f"{base}torch-2.14.0%2Brocm10-cp314-cp314-linux_x86_64.whl", None)
    assert find(True) == (f"{base}torch-2.14.0%2Brocm10-cp314-cp314-win_amd64.whl", None)
    with pytest.raises(rm.ManifestError, match="0 files"):
        rm.in_index("https://index.example", "torch", "2.14.0", False, "cp314")


def test_only_accelerator_packages_are_taken_from_its_index(monkeypatch):
    locked = ("numpy==2.5.5\nrocm==10.3.0rc0\nrocm-sdk-core==10.3.0rc0\n"
              "amd-torch-device-gfx1151==2.14.0+rocm10.3.0rc0\n"
              "torch==2.14.0+rocm10.3.0rc0\ntriton==3.9.0+git0a.rocm10.3.0rc0\n")
    uv = rm.Uv(rm.BUILDS["rocm-linux-x86_64"], "3.14.7")
    monkeypatch.setattr(uv, "compile", lambda *a: locked)
    assert set(uv.accelerated("index", [])) == {
        "rocm", "rocm-sdk-core", "amd-torch-device-gfx1151", "torch", "triton"}
    monkeypatch.setattr(uv, "compile", lambda *a: "nvidia-nvtx==13.2.75\ntorch==2.14.0+cu132\n")
    assert set(uv.accelerated("index", [])) == {"torch"}


def test_glibc_tags():
    assert rm.tagged_glibc("a-1-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl") == "2.27"
    assert rm.tagged_glibc("a-1-py3-none-any.whl") == "2.17"


def test_the_helper_wheel_answers_tritons_cache_lookup(tmp_path, monkeypatch):
    suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
    arguments = ("triton", "3.9.0+git0a", "cp314-cp314-linux_x86_64", f"hip_utils{suffix}",
                 b"binary", b"license")
    path = triton_helper.write_wheel(tmp_path / "a", *arguments)
    again = triton_helper.write_wheel(tmp_path / "b", *arguments)
    assert path.read_bytes() == again.read_bytes()
    entry = rm.local_entry(path)
    assert (entry["name"], entry["version"], entry["url"]) == (
        "thenoise-triton-helper", "3.9.0+git0a", path.name)
    with zipfile.ZipFile(path) as wheel:
        assert "Requires-Dist: triton==3.9.0+git0a" in wheel.read(
            "thenoise_triton_helper-3.9.0+git0a.dist-info/METADATA").decode()
        wheel.extractall(tmp_path / "site")

    class FileCacheManager:
        def get_file(self, filename):
            return f"cache/{filename}"

    cache = types.ModuleType("triton.runtime.cache")
    cache.FileCacheManager = FileCacheManager
    for name in ("triton", "triton.runtime"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "triton.runtime.cache", cache)
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    module, manager = triton_helper.CACHE_MANAGER.split(":")
    manager = getattr(__import__(module), manager)()
    assert Path(manager.get_file(f"hip_utils{suffix}")).read_bytes() == b"binary"
    assert manager.get_file("kernel.o") == "cache/kernel.o"
    assert manager.get_file(f"cuda_utils{suffix}") == f"cache/cuda_utils{suffix}"


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("gcc"), reason="needs gcc")
def test_the_cuda_helper_finds_the_driver_library(tmp_path):
    """The helper is built without a driver, and must load where there is one."""
    triton = tmp_path / "triton-3.8.0-cp314-cp314-linux_x86_64.whl"
    with zipfile.ZipFile(triton, "w") as wheel:
        wheel.writestr("triton/backends/nvidia/driver.c", """
            #include <Python.h>
            int cuInit(unsigned flags);
            static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "cuda_utils"};
            PyMODINIT_FUNC PyInit_cuda_utils(void) {
                return cuInit(0) ? NULL : PyModule_Create(&module);
            }""")
    helper = triton_helper.compile_linux(triton, "nvidia", sys.executable, tmp_path / "out")
    with zipfile.ZipFile(helper) as wheel:
        wheel.extractall(tmp_path / "site")
    (tmp_path / "driver").mkdir()
    subprocess.run(["gcc", "-shared", "-x", "c", "-", "-o", tmp_path / "driver" / "libcuda.so.1"],
                   input=b"int cuInit(unsigned flags) { return 0; }", check=True)
    subprocess.run([sys.executable, "-c", "import cuda_utils"], check=True, env={
        **os.environ, "PYTHONPATH": str(tmp_path / "site" / triton_helper.PACKAGE),
        "LD_LIBRARY_PATH": str(tmp_path / "driver")})


def test_the_manifest_describes_common_and_device_wheels(tmp_path, monkeypatch):
    """The whole path for one build, with the index and the downloads replaced."""
    pins = {"torch": "2.14.0+rocm10", "rocm-sdk-core": "10.3.0", "triton": "3.9.0+rocm10"}

    def accelerated(self, index, requirements):
        gpu = "gfx1151" if "[device-gfx1151]" in requirements[0] else None
        return {**pins, **({f"amd-torch-device-{gpu}": "2.14.0+rocm10"} if gpu else {})}

    def compile(self, requirements, *options):
        return ('[[packages]]\nname = "numpy"\nversion = "2.5.5"\nwheels = [{ url = '
                '"https://pypi.example/numpy-2.5.5-cp314-cp314-manylinux_2_28_x86_64.whl", '
                'size = 5, hashes = { sha256 = "ab" } }]\n')

    def resolve(uv, index, accelerated, others):
        assert others[-1].startswith("thenoise @ file://")
        return {**accelerated, "numpy": "2.5.5"}, {
            "thenoise": others[-1].split(" @ ")[1], "comfy-kitchen": others[0].split(" @ ")[1]}

    def entry(self, name, version, url, sha256=None, size=None):
        return ({"name": name, "version": version, "url": url, "sha256": "cd", "size": 7},
                "2.34" if name == "torch" else "2.28")

    def helper(build, wheels, urls, python, out):
        return triton_helper.write_wheel(out, "triton", pins["triton"], "cp314-cp314-any",
                                         "hip_utils.so", b"x", None)

    monkeypatch.setattr(rm.Uv, "accelerated", accelerated)
    monkeypatch.setattr(rm.Uv, "compile", compile)
    monkeypatch.setattr(rm, "resolve", resolve)
    monkeypatch.setattr(rm, "in_index", lambda index, name, version, *_: (
        f"https://amd.example/{name}-{version}.whl", None))
    monkeypatch.setattr(rm, "device_extras", lambda _: ["gfx1151", "gfx942"])
    monkeypatch.setattr(rm.Wheels, "fetch", lambda self, url: None)
    monkeypatch.setattr(rm.Wheels, "entry", entry)
    monkeypatch.setattr(rm, "linux_helper", helper)
    wheel = tmp_path / "thenoise-0.21.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    rm.main(["--wheel", str(wheel), "--out", str(tmp_path / "out"),
             "--build", "rocm-linux-x86_64"])
    manifest = json.loads((tmp_path / "out" / rm.MANIFEST).read_text())
    assert (manifest["schema_version"], manifest["thenoise"]) == (1, "0.21.0")
    build = manifest["builds"]["rocm-linux-x86_64"]
    assert build["min_glibc"] == "2.34"
    assert build["env"]["MIOPEN_FIND_MODE"] == "FAST"
    packages = {package["name"]: package for package in build["packages"]}
    assert set(packages) == {*pins, "numpy", "comfy-kitchen", "thenoise",
                             "thenoise-triton-helper"}
    assert "+rocm" in packages["comfy-kitchen"]["version"]
    # AMD has nothing for gfx942 here, so the manifest does not offer it.
    assert {gpu: [p["name"] for p in listed] for gpu, listed in build["devices"].items()} == {
        "gfx1151": ["amd-torch-device-gfx1151"]}
    for name in ("thenoise", "thenoise-triton-helper"):
        assert (tmp_path / "out" / packages[name]["url"]).stat().st_size == packages[name]["size"]


def test_the_windows_build_needs_its_helper(tmp_path):
    with pytest.raises(rm.ManifestError, match="--windows-helper"):
        rm.describe_build("rocm-windows-x86_64", tmp_path / "w", tmp_path, None)
