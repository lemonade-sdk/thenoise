# ===========================================================================
# build_portable_cuda.ps1 — Assemble a relocatable "portable" thenoise bundle
# for Windows with an NVIDIA GPU.
#
# Windows counterpart of build-scripts/build_portable_cuda.sh: standalone
# CPython + the CUDA torch wheels + thenoise + the CUDA launcher at the bundle
# root. Copy the directory to any Windows x86_64 machine with an NVIDIA GPU and
# a driver, and run `thenoise.bat` with nothing installed.
#
# There is no GPU target to pick: the CUDA wheels carry PTX and the SASS of
# every architecture PyTorch builds for, which is why this script takes no
# argument where build_portable.ps1 takes a gfx target.
#
# Triton comes from triton-windows (the triton-lang project's Windows build,
# which carries both the NVIDIA and the AMD backends) because upstream `triton`
# publishes no Windows wheels and torch declares its triton requirement only for
# Linux. Its minor version is tied to torch's, so the pin below has to move with
# TorchVer: torch 2.14 goes with Triton 3.8, and the wheel bundles both TinyCC
# (the C compiler Triton's JIT glue needs) and a CUDA toolchain with ptxas. That
# is why this launcher, unlike the ROCm one, leaves torch.compile on.
#
# Usage: build_portable_cuda.ps1
#
# Environment overrides (all optional):
#   THENOISE_ROOT   output bundle root  (default: $env:RUNNER_TEMP\thenoise-cuda-build\thenoise)
#   PBS_TAG         python-build-standalone release tag
#   PBS_PY          CPython version from that tag
#   TORCH_VER       torch version (+ cuNNN local stamp)
#   TORCHVISION_VER torchvision version
#   TORCH_INDEX     CUDA wheel index
# ===========================================================================

$ErrorActionPreference = "Stop"

$Root = $env:THENOISE_ROOT
if (-not $Root) {
  $base = if ($env:RUNNER_TEMP) { $env:RUNNER_TEMP } else { $env:TEMP }
  $Root = Join-Path $base "thenoise-cuda-build\thenoise"
}
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)

$PbsTag = if ($env:PBS_TAG) { $env:PBS_TAG } else { "20260901" }
$PbsPy = if ($env:PBS_PY) { $env:PBS_PY } else { "3.14.7" }
$TorchVer = if ($env:TORCH_VER) { $env:TORCH_VER } else { "2.14" }
$TorchVisionVer = if ($env:TORCHVISION_VER) { $env:TORCHVISION_VER } else { "0.29" }
$TorchIndex = if ($env:TORCH_INDEX) { $env:TORCH_INDEX } else { "https://download.pytorch.org/whl/cu132" }
$TritonPin = if ($env:TRITON_PIN) { $env:TRITON_PIN } else { "triton-windows<3.9" }   # the minor torch 2.14 declares
# PyPI wheel: the fork's are HIP-only.
$ComfyVer = if ($env:COMFY_KITCHEN_VER) { $env:COMFY_KITCHEN_VER } else { "0.2.44" }

$SP = "Lib\site-packages"
$SPDir = Join-Path $Root $SP
$Py = Join-Path $Root "python.exe"

function say { param([string]$m) Write-Host "[build] $m" -ForegroundColor Blue }

# pip helper with a raised recursion limit — see build_portable.ps1.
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
tar -xzf $PyTmpTar -C $PyTmp
Remove-Item -Force $PyTmpTar -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force $Root -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force (Split-Path $Root -Parent) | Out-Null
Move-Item "$PyTmp\python" $Root
Remove-Item -Recurse -Force $PyTmp -ErrorAction SilentlyContinue
& $Py --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# ---------------------------------------------------------- 2. torch + deps --
say "Installing CUDA torch $TorchVer from $TorchIndex"
$env:PATH = "$Root;${Root}\Scripts;$env:PATH"
pip-deep install --index-url $TorchIndex `
  --extra-index-url https://pypi.org/simple/ `
  "torch==${TorchVer}"
pip-deep install --index-url $TorchIndex `
  --extra-index-url https://pypi.org/simple/ `
  "torchvision==${TorchVisionVer}"
pip-deep install $TritonPin

say "Installing comfy-kitchen (PyPI)"
pip-deep install "comfy-kitchen==${ComfyVer}"

say "Installing thenoise + dependencies (from $RepoRoot)"
# torch is intentionally absent from pyproject.toml. A constraints file is
# cheap insurance to pin the already-installed CUDA torch/torchvision.
$Constraints = Join-Path $env:TEMP "thenoise-cuda-constraints.txt"
Set-Content -Path $Constraints -Value "torch==${TorchVer}`ntorchvision==${TorchVisionVer}"
pip-deep install --constraint $Constraints $RepoRoot
& $Py -m pip freeze > (Join-Path $Root "requirements-frozen.txt")

# `--recipe NAME` and `thenoise models download` read these with no checkout next
# to the bundle: built_in_dir() looks for them beside the bundle root, which is
# where python.exe lives in this layout.
say "Bundling recipes and pool manifests"
Copy-Item -Recurse (Join-Path $RepoRoot "recipes") (Join-Path $Root "recipes")
Copy-Item -Recurse (Join-Path $RepoRoot "pools") (Join-Path $Root "pools")

# -------------------------------------------------------------- 3. launcher --
say "Creating launcher"
$LauncherSrc = Join-Path (Split-Path -Parent $PSCommandPath) "thenoise-cuda-launcher.bat"
Copy-Item $LauncherSrc "$Root\thenoise.bat"

# --------------------------------------------------------------- 4. trim ----
say "Trimming bundle size"
Set-Location $Root

Get-ChildItem $SPDir -Directory -ErrorAction SilentlyContinue |
  Where-Object { $_.Name -match '^(pip|wheel)[-.].*$' } |
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem $Root -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue |
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem $Root -Recurse -Filter "*.pyc" -ErrorAction SilentlyContinue |
  Remove-Item -Force -ErrorAction SilentlyContinue

# torch test/benchmark (NOT torch.testing - imported at runtime)
Remove-Item -Recurse -Force "$SPDir\torch\test", "$SPDir\torch\benchmarks" -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force "$SPDir\torchvision\tests", "$SPDir\triton\test" -ErrorAction SilentlyContinue

# Heavy packages not needed for inference (defensive - most are optional extras
# that were never installed).
foreach ($p in @("pyarrow", "opencv", "cv2", "onnx", "pandas", "plotly",
                 "datasets", "evaluate", "peft", "timm", "boto3", "botocore",
                 "s3transfer", "tensorizer")) {
  Get-ChildItem $SPDir -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -like "$p*" } |
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}

foreach ($d in @("test", "tkinter", "idlelib", "turtledemo", "ensurepip")) {
  Remove-Item -Recurse -Force "$Root\Lib\$d" -ErrorAction SilentlyContinue
}

# Do NOT strip DLLs/PYDs - torch's CUDA libraries rely on their exact layout.

# ------------------------------------------------------------- 5. verify ----
say "Verifying bundle"
$env:PATH = "$SPDir\torch\lib;$Root;${Root}\Scripts;$env:PATH"
& $Py -c "import torch; assert torch.version.cuda is not None, torch.__version__; assert torch.version.hip is None, torch.__version__; print('torch', torch.__version__, 'CUDA', torch.version.cuda)"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py -c "import torchvision, triton; print('torchvision', torchvision.__version__, 'triton', triton.__version__)"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py -c "import thenoise, av, huggingface_hub; print('thenoise import OK; av', av.__version__)"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
# The recipe and pool sets have to be found by the bundled interpreter, not by
# this checkout, and `models` has to answer from them.
foreach ($pair in @(@("recipes", "import thenoise.store.recipes as r; print(r.built_in_dir())"),
                    @("pools", "import thenoise.store.pools as p; print(p.pools_dir())"))) {
  $Found = & $Py -c $pair[1]
  $Want = (Resolve-Path (Join-Path $Root $pair[0])).Path
  if ("$Found".ToLower() -ne $Want.ToLower()) {
    say "bundled $($pair[0])\ not found by the bundled interpreter (found: $Found)"
    exit 1
  }
}
$Listed = & $Py -m thenoise models list
if ($LASTEXITCODE -ne 0) { say "models list failed"; exit $LASTEXITCODE }
$Listed | Select-Object -First 1
$Pools = & $Py -m thenoise models pools
if ($LASTEXITCODE -ne 0) { say "models pools failed"; exit $LASTEXITCODE }
$Pools | Select-Object -First 1

say "=== Bundle size ==="
$Size = (Get-ChildItem $Root -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
say ("{0:N0} MB total" -f ($Size / 1MB))

if ($env:GITHUB_ENV) {
  [System.IO.File]::AppendAllText($env:GITHUB_ENV, "THENOISE_ROOT=$Root`r`n")
}

say "Done: $Root"
