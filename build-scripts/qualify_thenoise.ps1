# ===========================================================================
# qualify_thenoise.ps1 — GPU smoke test for a portable Windows thenoise bundle.
# Windows counterpart of build-scripts/qualify_thenoise.sh.
#
# Runs on a real Strix Halo / Strix Point Windows box (gfx1151). Verifies the
# bundle imports, sees the GPU, fetches the Anima recipe, and runs the same small
# generation three times: once the way the launcher runs it, which has to pass; once
# with compilation turned on; and once with compilation on and nothing but the bundle
# on PATH. The last two only report. Writes a small JSON report.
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

function Invoke-Generation {
  param([string]$Label, [string]$DynamoDisable, [switch]$SelfContained)
  $png = Join-Path $OutDir "qualification-$Label.png"
  $log = Join-Path $OutDir "generate-$Label.log"
  Remove-Item $png -ErrorAction SilentlyContinue
  # An empty $DynamoDisable keeps the variable out of the environment, which is
  # how thenoise.bat decides for itself - the path an installed bundle takes.
  if ($DynamoDisable) { $env:TORCHDYNAMO_DISABLE = $DynamoDisable }
  else { Remove-Item Env:TORCHDYNAMO_DISABLE -ErrorAction SilentlyContinue }
  # Every pass gets its own empty compile caches. thenoise.bat pins neither triton's nor
  # inductor's, so by default they live under the user profile and outlive the job: a
  # pass that found kernels somebody else's compiler had already built would neither
  # exercise the toolchain nor show the cost of compiling in its timing. -SelfContained
  # additionally leaves PATH with the bundle and the system only, and drops what a Visual
  # Studio prompt sets, so a pass that works like this works on a machine with no
  # toolchain - the launcher adds its own runtime directories, but not the clang under
  # _rocm_sdk_core\lib\llvm\bin, so a failure names what the bundle does not ship.
  $touch = @("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR")
  if ($SelfContained) {
    $touch = $touch + @("PATH", "CC", "CXX", "CUDACXX", "INCLUDE", "LIB")
  }
  $saved = @{}
  foreach ($v in $touch) {
    if (Test-Path "Env:$v") { $saved[$v] = (Get-Item "Env:$v").Value }
    else { $saved[$v] = $null }
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
  }
  Set-Item Env:TRITON_CACHE_DIR -Value (New-EmptyDir "cache-$Label-triton")
  Set-Item Env:TORCHINDUCTOR_CACHE_DIR -Value (New-EmptyDir "cache-$Label-inductor")
  if ($SelfContained) {
    $env:PATH = @($Root, $SPDir, "$SPDir\torch\lib",
                  "$env:SystemRoot\System32", $env:SystemRoot) -join ";"
  }
  $scope = ""
  if ($SelfContained) { $scope = "; bundle PATH only" }
  Write-Host "=== run one generation ($Label; TORCHDYNAMO_DISABLE='${env:TORCHDYNAMO_DISABLE}'$scope) ==="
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

# The launcher leaves compilation off, so the first generation asks for nothing and it
# has to pass. The second turns compilation on (any value of TORCHDYNAMO_DISABLE other
# than 1 does) and only reports.
#
# Who supplies the compiler gets written down first: the POSIX launcher points CC at the
# clang the bundle ships and the Windows one cannot, so a compiled run here may be
# borrowing the runner's. The third generation asks for compilation with nothing but the
# bundle and the system on PATH, which is the question that matters for a downloaded
# bundle. Neither of the last two gates anything yet.
$report = Join-Path $PSScriptRoot "toolchain_report.py"
$toolchainLog = Join-Path $OutDir "toolchain.log"
cmd /c "`"$Py`" `"$report`" --root `"$Root`" > `"$toolchainLog`" 2>&1"
Get-Content $toolchainLog -ErrorAction SilentlyContinue | Out-Host
$eager = Invoke-Generation -Label "eager"
if ($eager.exit -ne 0 -or $eager.png_bytes -eq 0) {
  Fail-Report "generation failed (exit $($eager.exit)); see generate-eager.log"
}
$compiled = Invoke-Generation -Label "compiled" -DynamoDisable "0"
if ($compiled.exit -ne 0 -or $compiled.png_bytes -eq 0) {
  Write-Host "WARNING: the compiled generation failed (exit $($compiled.exit)); it gates nothing, and needs the C++ build tools on this machine" -ForegroundColor Yellow
}
$bundled = Invoke-Generation -Label "selfcontained" -DynamoDisable "0" -SelfContained
if ($bundled.exit -ne 0 -or $bundled.png_bytes -eq 0) {
  Write-Host "WARNING: compilation needs a toolchain outside the bundle (exit $($bundled.exit)); see generate-selfcontained.log" -ForegroundColor Yellow
}

Report $Pass "bundle qualified on gfx1151 (imports + GPU + $Recipe generation OK)" @{
  eager_seconds       = $eager.seconds
  compiled_seconds    = $compiled.seconds
  compiled_ok         = ($compiled.exit -eq 0 -and $compiled.png_bytes -gt 0)
  selfcontained_seconds = $bundled.seconds
  selfcontained_ok    = ($bundled.exit -eq 0 -and $bundled.png_bytes -gt 0)
}
Write-Host "=== qualification PASS ==="
