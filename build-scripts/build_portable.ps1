# ===========================================================================
# build_portable.ps1 — Assemble a relocatable "portable" thenoise bundle for
# Windows (AMD ROCm).
#
# Produces a self-contained directory (standalone CPython + PyTorch ROCm
# Windows wheels + the bundled ROCm runtime DLLs from rocm-sdk-core + thenoise
# itself) with a `thenoise.bat` launcher at the root. Copy the directory to any
# Windows x86_64 machine with a matching AMD GPU and run `thenoise.bat` with
# nothing installed.
#
# This is the Windows counterpart of build-scripts/build_portable.sh. Key differences
# from the Linux build:
#   * Portable CPython is the x86_64-pc-windows-msvc python-build-standalone
#     build. The interpreter is python.exe at the bundle root and
#     site-packages is Lib\site-packages (not bin/python3.13 +
#     lib/pythonX/site-packages).
#   * DLLs resolve via PATH (not LD_LIBRARY_PATH).
#   * ROCm runtime DLLs live in _rocm_sdk_core\bin (amdhip64_7.dll, hiprtc,
#     amd_comgr.dll, ...) and are kept on PATH by the launcher; unlike the
#     Linux build, _rocm_sdk_core\bin must NOT be removed.
#   * Triton's HIP launch glue (hip_utils) is precompiled here, the way the
#     Linux build precompiles it with gcc: triton-windows would otherwise
#     build it on the user's machine with the ROCm wheel's clang-cl, which
#     needs an MSVC + Windows SDK install. The build machine needs the VC
#     toolchain (GitHub runners carry it). Kernel compilation itself stays
#     at runtime, inside libtriton.pyd.
#
# Usage: build_portable.ps1 <gfx_target>
#   <gfx_target> is either an exact device (gfx1151) or a family name that
#   expands to every device variant of that family (gfx103X, gfx110X,
#   gfx120X) - see the device-extras mapping below.
#
# Environment overrides (all optional):
#   THENOISE_ROOT   output bundle root  (default: $env:RUNNER_TEMP\thenoise-build\thenoise)
#   PBS_TAG         python-build-standalone release tag  
#   PBS_PY          CPython version from that tag        
#   PYVER           CPython ABI short tag                
#   TORCH_VER       torch version + rocm stamp           
#   TORCHVISION_VER torchvision version + rocm stamp     
#   TORCH_INDEX     AMD torch wheel index                
# ===========================================================================
param(
  [Parameter(Mandatory = $true, Position = 0)]
  [string]$GfxTarget
)

$ErrorActionPreference = "Stop"

$Root = $env:THENOISE_ROOT
if (-not $Root) {
  $base = if ($env:RUNNER_TEMP) { $env:RUNNER_TEMP } else { $env:TEMP }
  $Root = Join-Path $base "thenoise-build\thenoise"
}
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)

$PbsTag = if ($env:PBS_TAG) { $env:PBS_TAG } else { "20260901" }
$PbsPy = if ($env:PBS_PY) { $env:PBS_PY } else { "3.14.7" }
$PyVer = if ($env:PYVER) { $env:PYVER } else { "3.14" }
$TorchVer = if ($env:TORCH_VER) { $env:TORCH_VER } else { "2.14.0+rocm10.3.0rc0" }
$TorchVisionVer = if ($env:TORCHVISION_VER) { $env:TORCHVISION_VER } else { "0.29.0+rocm10.3.0rc0" }
$TorchIndex = if ($env:TORCH_INDEX) { $env:TORCH_INDEX } else { "https://rc.repo.amd.com/rocm/whl-next/" }
# ROCm fork wheel; rationale and gate: FORK.md in lemonade-sdk/comfy-kitchen.
$ComfyWheel = if ($env:COMFY_KITCHEN_ROCM_WHEEL) { $env:COMFY_KITCHEN_ROCM_WHEEL } else {
  "https://github.com/lemonade-sdk/comfy-kitchen/releases/download/tn3/comfy_kitchen-0.2.44+rocm10.3.0.tn3-cp312-abi3-win_amd64.whl"
}

$SP = "Lib\site-packages"
$SPDir = Join-Path $Root $SP
$Py = Join-Path $Root "python.exe"

function say { param([string]$m) Write-Host "[build] $m" -ForegroundColor Blue }
function warn { param([string]$m) Write-Host "[build:warning] $m" -ForegroundColor Yellow }

# ------------------------------------------- gfx target -> wheel device extras --
# The torch/torchvision wheels on the AMD index expose one extra PER DEVICE
# (device-gfx1030 ... device-gfx1036, device-gfx1100 ... device-gfx1103,
# device-gfx1200/1201/1250, ...); there is no device-gfx103X / gfx110X /
# gfx120X extra. So the "family" targets used by CI must expand to every
# variant in the family.
switch -CaseSensitive ($GfxTarget) {
  "gfx103X" { $GfxDevices = "device-gfx1030,device-gfx1031,device-gfx1032,device-gfx1033,device-gfx1034,device-gfx1035,device-gfx1036"; break }
  "gfx110X" { $GfxDevices = "device-gfx1100,device-gfx1101,device-gfx1102,device-gfx1103"; break }
  "gfx120X" { $GfxDevices = "device-gfx1200,device-gfx1201,device-gfx1250"; break }
  default {
    if ($GfxTarget -clike "*X") {
      $fallback = $GfxTarget -creplace 'X', '0'
      warn "no device list for family target '$GfxTarget'; falling back to X->0 ($fallback). Add a case above if this family has more than one SKU."
      $GfxDevices = "device-$fallback"
    } else {
      $GfxDevices = "device-$GfxTarget"
    }
  }
}

# pip helper with a raised recursion limit. Some large dependency graphs (e.g.
# vLLM's) make pip's resolvelib RecursionError; thenoise's is simpler, but this
# is cheap insurance and harmless.
function pip-deep {
  & $Py -c "import sys; sys.setrecursionlimit(20000); from pip._internal.cli.main import main; sys.exit(main(sys.argv[1:]))" @args
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

function download {
  param([string]$Url, [string]$Out)
  curl.exe -fsSL -o $Out $Url
  if ($LASTEXITCODE -ne 0) { throw "download failed: $Url" }
}

# ---------------------------------------------------------------- 1. Python --
say "Downloading portable CPython $PbsPy ($PbsTag)"
$PbsUrl = "https://github.com/astral-sh/python-build-standalone/releases/download/${PbsTag}/cpython-${PbsPy}+${PbsTag}-x86_64-pc-windows-msvc-install_only.tar.gz"
$PyTmp = "$Root-python-dl"
$PyTmpTar = "$PyTmp.tar.gz"
Remove-Item -Recurse -Force $PyTmp, $PyTmpTar -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $PyTmp | Out-Null
download $PbsUrl $PyTmpTar
# python-build-standalone extracts to a single python/ directory.
tar -xzf $PyTmpTar -C $PyTmp
Remove-Item -Force $PyTmpTar -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force $Root -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force (Split-Path $Root -Parent) | Out-Null
Move-Item "$PyTmp\python" $Root
Remove-Item -Recurse -Force $PyTmp -ErrorAction SilentlyContinue
& $Py --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
# python-build-standalone install_only builds ship pip; make sure it + the
# build backend are current.
& $Py -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# ---------------------------------------------------------- 2. torch + deps --
say "Installing torch $TorchVer for $GfxTarget ($GfxDevices)"
$env:PATH = "$Root;${Root}\Scripts;$env:PATH"
pip-deep install --index-url $TorchIndex `
  --extra-index-url https://pypi.org/simple/ `
  "torch[${GfxDevices}]==${TorchVer}"
pip-deep install --index-url $TorchIndex `
  --extra-index-url https://pypi.org/simple/ `
  "torchvision[${GfxDevices}]==${TorchVisionVer}"
# Upstream triton ships no Windows wheels, and torch declares its Triton pin only
# for Linux, so this is the one place Triton enters a Windows bundle. The minor
# version has to be the one this torch was built against: the ROCm wheels carry
# Triton 3.9 (the index's triton-3.9.0+…rocm10.3.0rc0 answers the same ROCm stamp
# as TORCH_VER), where the CUDA wheels declare triton~=3.8.0. The pin allows that
# minor and stops a later one being pulled under the installed torch, so it moves
# together with TORCH_VER.
pip-deep install "triton-windows<3.10"

say "Installing comfy-kitchen (ROCm fork wheel)"
pip-deep install $ComfyWheel

say "Installing thenoise + dependencies (from $RepoRoot)"
# torch is intentionally absent from pyproject.toml. A constraints file is
# cheap insurance to pin the already-installed ROCm torch/torchvision.
$Constraints = Join-Path $env:TEMP "thenoise-constraints.txt"
Set-Content -Path $Constraints -Value "torch==${TorchVer}`ntorchvision==${TorchVisionVer}"
pip-deep install --constraint $Constraints $RepoRoot

# ------------------------------------------ 2b. precompile Triton HIP glue --
# The bundle's triton JIT-compiles hip_utils — the CPython shim over the HIP
# driver every first triton.jit launch needs — and on the AMD backend that
# build runs the ROCm wheel's clang-cl against HIP headers, which pull in
# windows.h: it dies on a machine with no MSVC + Windows SDK. Build it once
# here (the runner has the VC toolchain) with the bundle's own interpreter,
# then patch driver.py to load the artifact instead of compiling — the
# Windows counterpart of build_portable.sh's gcc precompile. Failures are
# not fatal: the bundle falls back to the runtime JIT, which is what worked
# on hosts that do have MSVC.
say "Pre-compiling Triton hip_utils for ${GfxTarget}"
$VsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$VsInstall = if (Test-Path $VsWhere) {
  & $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
}
if (-not $VsInstall) {
  warn "no Visual C++ toolchain on the build machine; hip_utils stays a runtime JIT (needs MSVC on the target)"
} else {
  & (Join-Path $VsInstall "Common7\Tools\Launch-VsDevShell.ps1") -Arch amd64 -SkipAutomaticLocation | Out-Null
  & $Py (Join-Path $PSScriptRoot "precompile_hip_utils_windows.py")
  if ($LASTEXITCODE -ne 0) {
    warn "hip_utils precompile failed; kernels will need MSVC on the target"
  }
}

# The recipe set, so `--recipe NAME` and `thenoise models list` work with no checkout
# next to the bundle (built_in_dir() looks for recipes/ beside the bundle root, which is
# where python.exe lives in this layout).
say "Bundling recipes"
Copy-Item -Recurse (Join-Path $RepoRoot "recipes") (Join-Path $Root "recipes")

# The pool manifests, for the same reason: `thenoise models download controlmaps` and
# `models pools` read pools/, which pools_dir() finds beside the bundle root.
say "Bundling pool manifests"
Copy-Item -Recurse (Join-Path $RepoRoot "pools") (Join-Path $Root "pools")


# -------------------------------------------------------------- 3. launcher --
say "Creating launcher"
$LauncherSrc = Join-Path (Split-Path -Parent $PSCommandPath) "thenoise-launcher.bat"
Copy-Item $LauncherSrc "$Root\thenoise.bat"

# --------------------------------------------------------------- 4. trim ----
say "Trimming bundle size"
Set-Location $Root

# pip/wheel are not needed at runtime (keep setuptools - torch's
# cpp_extension may need it).
Get-ChildItem $SPDir -Directory -ErrorAction SilentlyContinue |
  Where-Object { $_.Name -match '^(pip|wheel)[-.].*$' } |
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

# torch test/benchmark (NOT torch.testing - imported at runtime)
Remove-Item -Recurse -Force "$SPDir\torch\test", "$SPDir\torch\benchmarks" -ErrorAction SilentlyContinue

# Heavy packages not needed for inference (defensive - most are optional extras
# that were never installed).
foreach ($p in @("pyarrow", "opencv", "cv2", "onnx", "pandas", "plotly",
                 "datasets", "evaluate", "peft", "timm", "boto3", "botocore",
                 "s3transfer", "tensorizer")) {
  Get-ChildItem $SPDir -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -like "$p*" } |
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}

# Trim Python stdlib we don't need. Keep include/ - cpp_extension may need
# Python.h.
foreach ($d in @("test", "tkinter", "idlelib", "turtledemo", "ensurepip")) {
  Remove-Item -Recurse -Force "$Root\Lib\$d" -ErrorAction SilentlyContinue
}

# rocprofiler-sdk ships its Python bindings for every CPython it was built
# against; only the bundle's own ABI is ever on sys.path. No-op where the wheel
# does not lay the bindings out per interpreter.
Get-ChildItem "$SPDir\_rocm_sdk_core\lib" -Directory -ErrorAction SilentlyContinue |
  Where-Object { $_.Name -like "python3.*" -and $_.Name -ne "python$PyVer" } |
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

# Vendored SDK self-tests.
Get-ChildItem "$SPDir\_rocm_sdk_core\share\rocprofiler-sdk", "$SPDir\_rocm_sdk_core\share\amd_smi" `
  -Directory -Filter "tests" -ErrorAction SilentlyContinue |
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

# The Linux build also drops librpp and Triton's CUDA toolchain. Neither is
# touched here: the Windows bundle installs triton-windows, and which backend a
# ROCm GPU resolves to there is not something this script establishes.

# Do NOT strip DLLs/PYDs - AMD ROCm wheels rely on their exact layout.

# ------------------------------------------------------------- 5. verify ----
say "Verifying bundle"
# DLL resolution on Windows is PATH-based.
$env:PATH = "$SPDir\_rocm_sdk_core\bin;$SPDir\torch\lib;$Root;${Root}\Scripts;$env:PATH"
& $Py -c "import torch; assert 'rocm' in torch.__version__, torch.__version__; print('torch', torch.__version__)"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py -c "import torchvision; print('torchvision', torchvision.__version__)"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py -c "import thenoise; print('thenoise import OK')"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py -c "import av; print('av', av.__version__)"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py -m thenoise --help 2>$null
# The recipe set has to be found by the bundled interpreter, not by this checkout.
$Found = & $Py -c "import thenoise.store.recipes as r; print(r.built_in_dir())"
$Want = (Resolve-Path (Join-Path $Root "recipes")).Path
if ($Found.ToLower() -ne $Want.ToLower()) {
  say "bundled recipes\ not found by built_in_dir() (found: $Found)"
  exit 1
}
$Listed = & $Py -m thenoise models list
if ($LASTEXITCODE -ne 0) { say "models list failed"; exit $LASTEXITCODE }
$Listed | Select-Object -First 1
$Found = & $Py -c "import thenoise.store.pools as p; print(p.pools_dir())"
$Want = (Resolve-Path (Join-Path $Root "pools")).Path
if ($Found.ToLower() -ne $Want.ToLower()) {
  say "bundled pools\ not found by pools_dir() (found: $Found)"
  exit 1
}
$Pools = & $Py -m thenoise models pools
if ($LASTEXITCODE -ne 0) { say "models pools failed"; exit $LASTEXITCODE }
$Pools | Select-Object -First 1

# The verify imports above write bytecode, so this sweep cannot live with the
# other trims.
Get-ChildItem $Root -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue |
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem $Root -Recurse -Filter "*.pyc" -ErrorAction SilentlyContinue |
  Remove-Item -Force -ErrorAction SilentlyContinue

say "=== Bundle size ==="
$Size = (Get-ChildItem $Root -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
say ("{0:N0} MB total" -f ($Size / 1MB))

# Export the root for later workflow steps (artifact upload). AppendAllText
# writes UTF-8 without a BOM (Out-File -Encoding utf8 adds one in Windows
# PowerShell 5.1, which corrupts GITHUB_ENV).
if ($env:GITHUB_ENV) {
  [System.IO.File]::AppendAllText($env:GITHUB_ENV, "THENOISE_ROOT=$Root`r`n")
}

say "Done: $Root"
