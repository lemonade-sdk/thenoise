# ===========================================================================
# qualify_thenoise.ps1 — GPU smoke test for a portable Windows thenoise bundle.
# Windows counterpart of build-scripts/qualify_thenoise.sh.
#
# Runs on a real Strix Halo / Strix Point Windows box (gfx1151). Verifies the
# bundle imports, sees the GPU, launches its own Triton kernels with a cold
# cache and no compiler, fetches the Anima recipe, and runs the same small
# generation once eagerly and once with torch.compile, both with nothing but
# the bundle and the system on PATH: the machine being qualified is one with
# no C toolchain. Both generations have to pass. Writes a small JSON report.
#
# Usage: qualify_thenoise.ps1 -Root <bundle_root> -StoreDir <dir>
#                            [-Out <report.json>] [-Recipe <name>]
# ===========================================================================
param(
  [Parameter(Mandatory = $true)][string]$Root,
  [Parameter(Mandatory = $true)][string]$StoreDir,
  [string]$Out,
  [string]$Recipe = "Anima-Turbo-1.2-INT8"
)

$ErrorActionPreference = "Stop"

if (-not $Out) { $Out = Join-Path (Split-Path $StoreDir -Parent) "qualification.json" }
$SPDir = Join-Path $Root "Lib\site-packages"
$Py = Join-Path $Root "python.exe"
$Launcher = Join-Path $Root "thenoise.bat"
if (-not (Test-Path $Py)) {
  Write-Error "no python.exe in $Root; not a portable thenoise bundle?"
  exit 1
}

$OutDir = Split-Path -Parent $Out
New-Item -ItemType Directory -Force $OutDir | Out-Null
$Pass = 0
$Fail = 1

function Report {
  param([int]$Status, [string]$Message, [hashtable]$Extra = @{})
  (@{ status = $Status; message = $Message } + $Extra) | ConvertTo-Json -Depth 4 | Set-Content -Path $Out
}

function Fail-Report {
  param([string]$Message)
  Report $Fail $Message
  Write-Host "qualification FAIL: $Message" -ForegroundColor Red
  exit 1
}

# DLL resolution on Windows is PATH-based: bundled ROCm runtime + torch libs.
$env:PATH = "$SPDir\_rocm_sdk_core\bin;$SPDir\_rocm_sdk_core\lib;$SPDir\_rocm_sdk_core\lib\llvm\lib;$SPDir\_rocm_sdk_libraries\bin;$SPDir\torch\lib;$SPDir;$Root;${Root}\Scripts;$env:PATH"
# The ROCm environment thenoise.bat sets, for the python calls below that skip it.
$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = "1"
$env:MIOPEN_FIND_MODE = "FAST"
$env:TRITON_DEFAULT_FP_FUSION = "1"
# The store is the caller's directory rather than the default one under the user's
# profile, which is what lets a persistent runner keep its checkpoints from run to
# run. Every command the bundle runs below reads it from here.
$env:HF_HUB_CACHE = $StoreDir

Write-Host "=== import checks ==="
try {
  $tv = (& $Py -c "import torch; print(torch.__version__)").Trim()
  Write-Host "torch $tv"
} catch {
  Fail-Report "torch import failed: $($_.Exception.Message)"
}
try {
  & $Py -c "import thenoise"
  if ($LASTEXITCODE -ne 0) { throw "non-zero exit" }
  Write-Host "thenoise import OK"
} catch {
  Fail-Report "thenoise import failed: $($_.Exception.Message)"
}

Write-Host "=== GPU check ==="
try {
  $gpu = (& $Py -c "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() > 0; print(torch.cuda.get_device_name(0))").Trim()
  Write-Host "GPU $gpu"
} catch {
  Fail-Report "no usable GPU: $($_.Exception.Message)"
}

Write-Host "=== download $Recipe ==="
# Idempotent: what the store has is not fetched again.
& $Py -m thenoise models download $Recipe
if ($LASTEXITCODE -ne 0) { Fail-Report "model download failed" }

function New-EmptyDir {
  param([string]$Name)
  $dir = Join-Path $OutDir $Name
  Remove-Item $dir -Recurse -Force -ErrorAction SilentlyContinue
  New-Item -ItemType Directory -Force $dir | Out-Null
  return $dir
}

Write-Host "=== triton kernels ==="
# Cold triton cache and no compiler in the environment: the first launch has
# to build the HIP glue and the kernels from what the bundle carries alone.
foreach ($v in @("CC", "CXX", "CUDACXX", "INCLUDE", "LIB")) {
  Remove-Item "Env:$v" -ErrorAction SilentlyContinue
}
$env:TRITON_CACHE_DIR = New-EmptyDir "cache-kernels-triton"
& $Py (Join-Path $PSScriptRoot "triton_smoke.py")
$smoke = $LASTEXITCODE
Remove-Item "Env:TRITON_CACHE_DIR" -ErrorAction SilentlyContinue
if ($smoke -ne 0) { Fail-Report "bundle triton kernels did not run" }

function Invoke-Generation {
  param([string]$Label, [Parameter(Mandatory = $true)][string]$DynamoDisable)
  $png = Join-Path $OutDir "qualification-$Label.png"
  $log = Join-Path $OutDir "generate-$Label.log"
  Remove-Item $png -ErrorAction SilentlyContinue
  # PATH is left with the bundle and the system only and what a Visual Studio prompt
  # sets is dropped, so a pass that works here works on a machine with no toolchain;
  # thenoise.bat prepends its own runtime directories to this. The compile caches are
  # per pass and empty, because the launcher pins neither triton's nor inductor's and
  # they default to the user profile, outliving the job: a pass served kernels another
  # run's compiler built would neither exercise the toolchain nor price compiling into
  # its timing.
  $touch = @("PATH", "CC", "CXX", "CUDACXX", "INCLUDE", "LIB",
             "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR")
  $saved = @{}
  foreach ($v in $touch) {
    if (Test-Path "Env:$v") { $saved[$v] = (Get-Item "Env:$v").Value }
    else { $saved[$v] = $null }
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
  }
  $env:PATH = @($Root, $SPDir, "$SPDir\torch\lib",
                "$env:SystemRoot\System32", $env:SystemRoot) -join ";"
  $env:TORCHDYNAMO_DISABLE = $DynamoDisable
  Set-Item Env:TRITON_CACHE_DIR -Value (New-EmptyDir "cache-$Label-triton")
  Set-Item Env:TORCHINDUCTOR_CACHE_DIR -Value (New-EmptyDir "cache-$Label-inductor")
  Write-Host "=== run one generation ($Label; TORCHDYNAMO_DISABLE=$DynamoDisable, bundle PATH only) ==="
  $cmdLine = "`"$Launcher`" generate --recipe `"$Recipe`" " +
    "--prompt `"a fox walking in the snow`" --steps 8 --guidance-scale 1 " +
    "--width 256 --height 256 --out `"$png`""
  # Run the bundle launcher via cmd so $LASTEXITCODE reliably reflects the .bat
  # exit code, and capture all output to the log.
  $started = Get-Date
  try {
    cmd /c "$cmdLine > `"$log`" 2>&1"
    $exit = $LASTEXITCODE
  } finally {
    foreach ($v in $saved.Keys) {
      if ($null -eq $saved[$v]) { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
      else { Set-Item "Env:$v" -Value $saved[$v] }
    }
  }
  $bytes = 0
  if (Test-Path $png) { $bytes = (Get-Item $png).Length }
  if ($exit -ne 0 -or $bytes -eq 0) { Get-Content $log -Tail 40 -ErrorAction SilentlyContinue | Out-Host }
  $secs = [math]::Round(((Get-Date) - $started).TotalSeconds, 1)
  Write-Host "generation $Label : exit $exit, $bytes bytes, $secs s"
  return @{ seconds = $secs; exit = $exit; png_bytes = $bytes }
}

# Both generations have to pass. The launcher leaves TORCHDYNAMO_DISABLE to thenoise,
# which turns compilation off only for GPUs it cannot compile for, so each pass states
# what it wants; the compiled one failing with a missing compiler means the bundle no
# longer carries everything it needs to build, which is a release-blocking regression.
$eager = Invoke-Generation -Label "eager" -DynamoDisable "1"
if ($eager.exit -ne 0 -or $eager.png_bytes -eq 0) {
  Fail-Report "eager generation failed (exit $($eager.exit)); see generate-eager.log"
}
$compiled = Invoke-Generation -Label "compiled" -DynamoDisable "0"
if ($compiled.exit -ne 0 -or $compiled.png_bytes -eq 0) {
  Fail-Report "compiled generation failed (exit $($compiled.exit)): the bundle does not compile on its own; see generate-compiled.log"
}

Report $Pass "bundle qualified on gfx1151 (imports + GPU + $Recipe eager and compiled)" @{
  eager_seconds    = $eager.seconds
  compiled_seconds = $compiled.seconds
}
Write-Host "=== qualification PASS ==="
