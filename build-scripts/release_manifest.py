#!/usr/bin/env python3
"""Write thenoise-manifest.json: the exact wheels of every environment of a release.

An installer such as Lemonade builds an environment for the user's GPU from the wheels
listed there. It resolves no versions and knows none of TheNoise's pins:

    {"schema_version": 1, "thenoise": "<version>", "source": "<commit URL>",
     "builds": {"<rocm|cuda>-<linux|windows>-x86_64": {
        "python": "<version>",      CPython to install
        "min_glibc": "<version>",   Linux only
        "env": {...},               variables the process needs
        "library_dirs": [...],      Windows only: PATH entries below site-packages
        "packages": [...],          the wheels every GPU needs
        "devices": {"gfx1151": [...]}}}}    ROCm only: the wheels one GPU adds

A package has a name, version, url, sha256 and size. A url without a scheme is a file
next to the manifest: the thenoise wheel and the wheels made here, which nobody
publishes. These are `rocm`, which AMD offers only as source, and thenoise_triton_helper
(see triton_helper.py).

The versions, indexes and variables are read from the bundles' build scripts and
launchers, so there is nothing to update here when those change. A setting this script
does not know stops it.

Needs uv, gcc and readelf. It downloads every ROCm wheel, about 17 GB for all GPUs on
both systems, because AMD's index states no hashes; --device limits that for a test.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import triton_helper

SCRIPTS = Path(__file__).resolve().parent
PYPI = "https://pypi.org/simple"
MANIFEST = "thenoise-manifest.json"
# AMD publishes no wheel of these.
SOURCE_ONLY = {"rocm"}
# A wheel finds its libraries itself, and the prebuilt helper replaces the compiler.
BUNDLE_ONLY_ENV = {"LD_LIBRARY_PATH", "CC", "CXX"}


@dataclass(frozen=True)
class Build:
    script: str
    launcher: str
    helper: str | None = None  # the Triton backend whose native helper is prebuilt

    @property
    def windows(self):
        return self.script.endswith(".ps1")


BUILDS = {
    "rocm-linux-x86_64": Build("build_portable.sh", "thenoise-launcher", "amd"),
    "rocm-windows-x86_64": Build("build_portable.ps1", "thenoise-launcher.bat", "amd"),
    "cuda-linux-x86_64": Build("build_portable_cuda.sh", "thenoise-cuda-launcher", "nvidia"),
    # triton-windows brings a C compiler, which builds cuda_utils on first use.
    "cuda-windows-x86_64": Build("build_portable_cuda.ps1", "thenoise-cuda-launcher.bat"),
}


class ManifestError(Exception):
    pass


# ---------------------------------------------------------------- build scripts --


def one(pattern, text, what):
    found = set(re.findall(pattern, text, re.M))
    if len(found) != 1:
        raise ManifestError(f"{what}: expected one value, found {sorted(found)}")
    return found.pop()


def script_pins(build):
    """The versions and index a build script uses when nothing overrides them."""
    text = (SCRIPTS / build.script).read_text(encoding="utf-8")

    def default(shell, powershell):
        if build.windows:
            pattern = rf'^\${powershell} = if \([^)]*\) {{[^}}]*}} else {{\s*"([^"]*)"\s*}}'
        else:
            pattern = rf'^{shell}="\${{\w+:-([^}}]*)}}"'
        return one(pattern, text, f"{build.script} {powershell if build.windows else shell}")

    requirements = [f"torch=={default('TORCH_VER', 'TorchVer')}",
                    f"torchvision=={default('TORCHVISION_VER', 'TorchVisionVer')}"]
    if "COMFY_KITCHEN_ROCM_WHEEL" in text:
        others = [f"comfy-kitchen @ {default('COMFY_WHEEL', 'ComfyWheel')}"]
    elif build.windows:
        others = [f"comfy-kitchen=={default('', 'ComfyVer')}"]
    else:
        others = [one(r'"(comfy-kitchen==)\$\{', text, build.script)
                  + one(r"\$\{COMFY_KITCHEN_VER:-([^}]*)\}", text, build.script)]
    if build.windows:
        # torch requires Triton only on Linux.
        others.append(one(r'"(triton-windows[^"]*)"', text, f"{build.script} triton-windows"))
    return {"python": default("PBS_PY", "PbsPy"), "index": default("TORCH_INDEX", "TorchIndex"),
            "torch": requirements, "others": others}


def launcher_settings(build):
    """The `env` and `library_dirs` that stand in for a bundle's launcher."""
    text = (SCRIPTS / build.launcher).read_text(encoding="utf-8")
    if not build.windows:
        exported = dict(re.findall(r"^\s*export (\w+)(?:=(.*))?$", text, re.M))
        env = {k: v for k, v in exported.items() if k not in BUNDLE_ONLY_ENV}
        settings = {"env": env}
    else:
        assigned = re.findall(r'^\s*set "(\w+)=(.*)"$', text, re.M)
        env = {k: v for k, v in assigned if k not in ("ROOT", "SP", "PATH") and k[0] != "_"}
        dirs = []
        for entry in one(r'^set "PATH=(.*)"$', text, f"{build.launcher} PATH").split(";"):
            if entry in ("%ROOT%", "%PATH%"):
                continue
            if not re.fullmatch(r"%SP%(\\\w+)*", entry):
                raise ManifestError(f"{build.launcher}: unknown PATH entry {entry}")
            dirs.append(entry[5:].replace("\\", "/") or ".")
        settings = {"env": env, "library_dirs": dirs}
    for name, value in env.items():
        if not re.fullmatch(r"[\w.:-]+", value):
            raise ManifestError(f"{build.launcher}: {name}={value} is not a fixed value")
    if build.helper:
        env["TRITON_CACHE_MANAGER"] = triton_helper.CACHE_MANAGER
    return settings


# ------------------------------------------------------------------------- uv --


class Uv:
    def __init__(self, build, python):
        platform = "windows" if build.windows else "x86_64-manylinux_2_39"
        self.target = ["--python-version", python, "--python-platform", platform]

    def compile(self, requirements, *options):
        """Resolve requirement lines, or the text of a pyproject.toml, for the target."""
        with tempfile.TemporaryDirectory() as temp:
            name = "requirements.in" if isinstance(requirements, list) else "pyproject.toml"
            source = Path(temp, name)
            source.write_text(requirements if isinstance(requirements, str)
                              else "\n".join(requirements) + "\n")
            binary = ["--only-binary", ":all:"]
            for package in sorted(SOURCE_ONLY):
                binary += ["--no-binary", package]
            result = subprocess.run(
                ["uv", "pip", "compile", source, "--quiet", "--no-config", "--no-header",
                 "--no-annotate", *self.target, *binary, *options],
                capture_output=True, text=True)
        if result.returncode:
            raise ManifestError(f"uv cannot resolve {requirements}:\n{result.stderr}")
        return result.stdout

    def accelerated(self, index, requirements):
        """The packages behind `requirements` that belong to the accelerator, as {name: version}.

        The index comes first and uv takes a package from the first index that has it, so
        nobody can slip in a package of that name through PyPI. ROCm release candidates
        depend on further pre-releases, hence the option.
        """
        locked = self.compile(requirements, "--index", index, "--prerelease", "allow")
        pins = dict(line.split("==") for line in locked.split())
        return {name: version for name, version in pins.items()
                if re.match(r"rocm|amd-", name) or re.search(r"\+.*(rocm|cu)\d", version)}


def resolve(uv, index, accelerated, others):
    """All packages of an environment as {name: version}, and those with a direct URL."""
    quoted = [json.dumps(f"{n}=={v}") for n, v in accelerated.items()]
    quoted += [json.dumps(requirement) for requirement in others]
    # `explicit` keeps everything but the named packages away from the accelerator's index.
    locked = uv.compile(
        '[project]\nname = "environment"\nversion = "0"\n'
        f"dependencies = [{', '.join(quoted)}]\n"
        f'[[tool.uv.index]]\nname = "accelerator"\nurl = "{index}"\nexplicit = true\n'
        "[tool.uv.sources]\n"
        + "".join(f'{name} = {{ index = "accelerator" }}\n' for name in accelerated))
    pins, direct = {}, {}
    for line in locked.splitlines():
        if " @ " in line:
            name, direct[name] = line.split(" @ ")
        else:
            name, pins[name] = line.split("==")
    return pins, direct


# --------------------------------------------------------------------- wheels --


def file_name(url):
    return unquote(urlparse(url).path.rsplit("/", 1)[-1])


def in_index(index, name, version, windows, abi):
    """The URL and SHA-256, if stated, of one package in a simple index."""
    with urllib.request.urlopen(f"{index.rstrip('/')}/{name}/", timeout=60) as response:
        base, page = response.url, response.read().decode()
    platform = "win_amd64" if windows else r"(?:\w+\.)*(?:manylinux\w*|linux)_x86_64"
    wheel = rf"-({abi}-{abi}|cp3\d+-abi3|py3-none)-({platform}|any)\.whl"
    found = []
    for href in re.findall(r'href="([^"]+)"', page):
        url, _, fragment = urljoin(base, href).partition("#")
        file = file_name(url)
        if name in SOURCE_ONLY:
            matches = file == f"{name}-{version}.tar.gz"
        else:
            matches = file.split("-")[1:2] == [version] and re.search(wheel + "$", file)
        if matches:
            found.append((url, fragment.removeprefix("sha256=") or None))
    if len(found) != 1:
        raise ManifestError(f"{index} has {len(found)} files for {name} {version}: {found}")
    return found[0]


def version_key(version):
    return tuple(int(part) for part in version.split("."))


def tagged_glibc(name):
    tags = re.findall(r"manylinux_(\d+)_(\d+)_x86_64", name)
    return min((".".join(t) for t in tags), key=version_key, default="2.17")


def needed_glibc(path):
    """The newest glibc the libraries and LLVM tools of a wheel without that tag need."""
    needed = {"2.17"}
    with zipfile.ZipFile(path) as wheel, tempfile.TemporaryDirectory() as temp:
        for info in wheel.infolist():
            if ".so" not in Path(info.filename).name and "/llvm/bin/" not in info.filename:
                continue
            member = Path(temp, "member")
            with wheel.open(info) as source, member.open("wb") as out:
                shutil.copyfileobj(source, out, 1 << 20)
            with member.open("rb") as data:
                if data.read(4) != b"\x7fELF":
                    continue
            shown = subprocess.run(["readelf", "--version-info", "--wide", member],
                                   check=True, capture_output=True, text=True).stdout
            needed.update(re.findall(r"Name: GLIBC_(\d+\.\d+)", shown))
    return max(needed, key=version_key)


def sha256_of(path):
    with open(path, "rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


class Wheels:
    """Downloads for what an index does not state, and remembers the answers in `work`."""

    KEPT = ("torch-", "triton-", "rocm_sdk_core-", "rocm-")  # read again below

    def __init__(self, work):
        self.work = work
        self.facts_file = work / "facts.json"
        self.facts = json.loads(self.facts_file.read_text()) if self.facts_file.exists() else {}
        work.mkdir(parents=True, exist_ok=True)

    def path(self, url):
        return self.work / file_name(url)

    def fetch(self, url):
        """Download to `path(url)`. An interrupted transfer is tried again."""
        target = self.path(url)
        if target.exists():
            return target
        partial = target.with_name(target.name + ".part")
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as response, \
                        partial.open("wb") as out:
                    shutil.copyfileobj(response, out, 1 << 20)
                    expected = int(response.headers["Content-Length"])
                    # AMD's release-candidate index deletes files after a while.
                    if expiry := re.search(r'expiry-date="([^"]+)"',
                                           response.headers.get("x-amz-expiration", "")):
                        print(f"note: {target.name} will be deleted by its server on "
                              f"{expiry[1]}", flush=True)
                if partial.stat().st_size == expected:
                    return partial.rename(target)
            except OSError as error:
                print(f"{target.name}: {error}", flush=True)
            time.sleep(5 * attempt)
        raise ManifestError(f"cannot download {url}")

    def entry(self, name, version, url, sha256=None, size=None):
        """The manifest entry of a published wheel and the glibc it needs."""
        file = file_name(url)
        untagged = file.endswith("-linux_x86_64.whl")
        if sha256 and not untagged:
            if size is None:
                request = urllib.request.Request(url, method="HEAD")
                with urllib.request.urlopen(request, timeout=60) as response:
                    size = int(response.headers["Content-Length"])
            facts = {"sha256": sha256, "size": size, "glibc": tagged_glibc(file)}
        elif url in self.facts:
            facts = self.facts[url]
        else:
            path = self.fetch(url)
            facts = {"sha256": sha256_of(path), "size": path.stat().st_size,
                     "glibc": needed_glibc(path) if untagged else tagged_glibc(file)}
            self.facts[url] = facts
            if not file.startswith(self.KEPT):
                path.unlink()
        if sha256 and facts["sha256"] != sha256:
            raise ManifestError(f"{url}: not the SHA-256 its index states")
        return ({"name": name, "version": version, "url": url,
                 "sha256": facts["sha256"], "size": facts["size"]}, facts["glibc"])

    def save(self):
        self.facts_file.write_text(json.dumps(self.facts, indent=1))


def local_entry(path):
    name, version = path.name.split("-")[:2]
    return {"name": re.sub(r"[-_.]+", "-", name).lower(), "version": version,
            "url": path.name, "sha256": sha256_of(path), "size": path.stat().st_size}


# ------------------------------------------------------------------- manifest --


def device_extras(torch_wheel):
    with zipfile.ZipFile(torch_wheel) as wheel:
        metadata = next(n for n in wheel.namelist() if n.endswith(".dist-info/METADATA"))
        text = wheel.read(metadata).decode()
    return re.findall(r"^Provides-Extra: device-(gfx\w+)\s*$", text, re.M)


def build_from_source(url, wheels, python, out):
    subprocess.run(["uv", "build", "--quiet", "--no-config", "--wheel", wheels.fetch(url),
                    "--python", python, "--out-dir", out, "--no-create-gitignore"],
                   # 1980-01-01, the first date a zip can hold: equal input, equal wheel.
                   check=True, env={**os.environ, "SOURCE_DATE_EPOCH": "315532800"})
    name, version = file_name(url).removesuffix(".tar.gz").rsplit("-", 1)
    return out / f"{name}-{version}-py3-none-any.whl"


def linux_helper(build, wheels, urls, python, out):
    subprocess.run(["uv", "python", "install", "--quiet", python], check=True)
    interpreter = subprocess.run(["uv", "python", "find", "--managed-python", python],
                                 check=True, capture_output=True, text=True).stdout.strip()
    soname = None
    if build.helper == "amd":
        with zipfile.ZipFile(wheels.fetch(urls["rocm-sdk-core"])) as core:
            soname = one(r"/(libamdhip64\.so\.\d+)$", "\n".join(core.namelist()), "libamdhip64")
    return triton_helper.compile_linux(
        wheels.fetch(urls["triton"]), build.helper, interpreter, out, soname)


def describe_build(name, thenoise, out, wheels, windows_helper=None, only=None):
    """One entry of the manifest's `builds`. The wheels made for it are left in `out`."""
    build = BUILDS[name]
    if build.windows and build.helper and not windows_helper:
        raise ManifestError(f"{name} needs --windows-helper, see triton_helper.py")
    pins = script_pins(build)
    settings = launcher_settings(build)
    python, index = pins["python"], pins["index"]
    abi = "cp" + "".join(python.split(".")[:2])
    uv = Uv(build, python)
    common = uv.accelerated(index, pins["torch"])

    def locate(package):
        return in_index(index, *package, build.windows, abi)

    devices = {}
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        torch_url, _ = locate(("torch", common["torch"]))
        extras = device_extras(wheels.fetch(torch_url)) if name.startswith("rocm") else []
        if unknown := set(only or ()) - set(extras):
            if extras:
                raise ManifestError(f"{name}: AMD publishes nothing for {sorted(unknown)}")
        extras = [e for e in extras if not only or e in only]

        def device_packages(extra):
            wanted = [re.sub("==", f"[device-{extra}]==", r) for r in pins["torch"]]
            return dict(uv.accelerated(index, wanted).items() - common.items())

        for extra, packages in zip(extras, pool.map(device_packages, extras)):
            # On Windows some extras are empty: AMD publishes nothing for these GPUs there.
            if packages:
                devices[extra] = packages
        accelerated = {**common, **{n: v for d in devices.values() for n, v in d.items()}}
        locked, direct = resolve(uv, index, accelerated,
                                 [*pins["others"], f"thenoise @ {thenoise.as_uri()}"])
        if missing := accelerated.items() - locked.items():
            raise ManifestError(f"{name}: lost {sorted(missing)} while resolving the rest")

        rest = [f"{n}=={v}" for n, v in locked.items() if n not in accelerated]
        pylock = tomllib.loads(uv.compile(rest, "--no-deps", "--format", "pylock.toml"))
        published = []
        for package in pylock["packages"]:
            # A project may offer a pure Python wheel besides the native one.
            native = [w for w in package["wheels"] if not w["url"].endswith("-any.whl")]
            (wheel,) = native or package["wheels"]
            published.append((package["name"], package["version"], wheel["url"],
                              wheel["hashes"]["sha256"], wheel["size"]))
        for package, url in direct.items():
            if package != "thenoise":
                published.append((package, file_name(url).split("-")[1], url))
        urls = {}
        for package, (url, sha256) in zip(accelerated, pool.map(locate, accelerated.items())):
            urls[package] = url
            if package not in SOURCE_ONLY:
                published.append((package, accelerated[package], url, sha256))
        urls.update({package[0]: package[2] for package in published})
        entries, floors = {}, set()
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for entry, glibc in pool.map(lambda package: wheels.entry(*package), published):
            entries[entry["name"]] = entry
            floors.add(glibc)
    wheels.save()

    made = [thenoise]
    for package in SOURCE_ONLY & set(accelerated):
        made.append(build_from_source(urls[package], wheels, python, out))
    if build.helper:
        made.append(windows_helper if build.windows
                    else linux_helper(build, wheels, urls, python, out))
    for path in made:
        if path.parent != out:
            path = Path(shutil.copy2(path, out))
        entry = local_entry(path)
        entries[entry["name"]] = entry
        if path.name.endswith("-linux_x86_64.whl"):
            floors.add(needed_glibc(path))
    triton = next(entries[n]["version"] for n in ("triton", "triton-windows") if n in entries)
    if build.helper and entries["thenoise-triton-helper"]["version"] != triton:
        raise ManifestError(f"{name}: the helper is not for Triton {triton}")

    specific = {package for packages in devices.values() for package in packages}
    described = {"python": python}
    if not build.windows:
        described["min_glibc"] = max(floors, key=version_key)
    described.update(settings)
    described["packages"] = [entries[n] for n in sorted(entries) if n not in specific]
    if name.startswith("rocm"):
        described["devices"] = {gpu: [entries[n] for n in sorted(packages)]
                                for gpu, packages in devices.items()}
    return described


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wheel", type=Path, required=True, help="the thenoise wheel")
    parser.add_argument("--out", type=Path, required=True,
                        help="new directory for the manifest and the wheels next to it")
    parser.add_argument("--build", action="append", choices=BUILDS, dest="builds",
                        help="describe only this build; may be repeated")
    parser.add_argument("--windows-helper", type=Path,
                        help="the wheel triton_helper.py packed from the Windows ROCm bundle")
    parser.add_argument("--device", action="append", dest="devices", metavar="GFX",
                        help="list only this GPU, such as gfx1151; may be repeated")
    parser.add_argument("--work", type=Path,
                        help="keep downloads and hashes here for the next run")
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty")
    args.out.mkdir(parents=True, exist_ok=True)
    out, thenoise = args.out.resolve(), args.wheel.resolve()
    commit = subprocess.run(["git", "-C", SCRIPTS, "rev-parse", "HEAD"],
                            check=True, capture_output=True, text=True).stdout.strip()
    with tempfile.TemporaryDirectory() as temp:
        wheels = Wheels((args.work or Path(temp)).resolve())
        builds = {}
        for name in args.builds or BUILDS:
            print(f"== {name}", flush=True)
            builds[name] = build = describe_build(
                name, thenoise, out, wheels, args.windows_helper, args.devices)
            common = sum(p["size"] for p in build["packages"])
            print(f"{len(build['packages'])} wheels, {common / 2**20:.0f} MiB; GPUs: "
                  f"{' '.join(build.get('devices', {})) or 'any'}", flush=True)
    manifest = {"schema_version": 1, "thenoise": thenoise.name.split("-")[1],
                "source": f"https://github.com/lemonade-sdk/thenoise/tree/{commit}",
                "builds": builds}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (ManifestError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"error: {error}")
