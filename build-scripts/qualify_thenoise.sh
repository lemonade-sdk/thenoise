#!/usr/bin/env bash
# qualify_thenoise.sh — GPU smoke test for a portable thenoise bundle.
#
# Runs on a real Strix Halo / Strix Point box (gfx1151) or NVIDIA GPU. Verifies
# the launcher runs, the bundle imports, the GPU is visible, the bundle's own
# Triton kernels launch with a cold cache and no compiler, the Anima recipe
# fetches, and one real generation completes. Writes a small JSON report.
#
# Every step that a user would perform goes through the bundle launcher with the
# runner's help stripped away, so a bundle that only works on a build machine
# fails here.
#
# Usage: qualify_thenoise.sh --root <bundle_root> --store-dir <dir>
#                           [--out <report.json>] [--recipe <name>]
set -euo pipefail

ROOT="" STORE_DIR="" REPORT="" RECIPE="Anima-Turbo-1.2-INT8"
while [ $# -gt 0 ]; do
  case "$1" in
    --root) ROOT="$2"; shift 2 ;;
    --store-dir) STORE_DIR="$2"; shift 2 ;;
    --out) REPORT="$2"; shift 2 ;;
    --recipe) RECIPE="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
[ -n "$ROOT" ] && [ -n "$STORE_DIR" ] || { echo "usage: qualify_thenoise.sh --root <dir> --store-dir <dir> [--out <json>]" >&2; exit 2; }
REPORT="${REPORT:-${STORE_DIR}/../qualification.json}"

PY="$ROOT/bin/python3"
LAUNCHER="$ROOT/bin/thenoise"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SP="$(echo "$ROOT"/lib/python3.*/site-packages)"
OUT="$(dirname "$REPORT")"
mkdir -p "$OUT"
PASS=0; FAIL=1

# The launcher sets these itself. They stay out of the ambient environment so
# nothing can pass by inheriting them instead of proving the launcher works.
LIBDIRS=""
for d in "$SP"/_rocm_sdk_*/lib "$SP"/torch/lib "$SP"/_rocm_sdk_core/lib/llvm/lib; do
  [ -d "$d" ] && LIBDIRS="$d${LIBDIRS:+:$LIBDIRS}"
done

# Checks that drive the bundled interpreter directly — the diagnostics, which a
# user never runs — need the library paths the launcher would have exported.
bundle_env() { env LD_LIBRARY_PATH="$LIBDIRS" "$@"; }

# A cold JIT cache and no compiler from the runner: a kernel served by an earlier
# run's cache, or assembled by a toolchain the bundle does not carry, says nothing
# about the machine a user installs on. The launcher supplies its own CC.
CACHE="$OUT/jit"; rm -rf "$CACHE"; mkdir -p "$CACHE/triton" "$CACHE/inductor"
real_env() {
  env -u LD_LIBRARY_PATH -u CC -u CXX -u CPATH -u CUDA_HOME -u CUDA_PATH \
      TRITON_CACHE_DIR="$CACHE/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor" "$@"
}

report() { # report <status> <msg>
  python3 - "$REPORT" "$1" "$2" <<'PY'
import json, sys
json.dump({"status": sys.argv[2], "message": sys.argv[3]}, open(sys.argv[1], "w"), indent=2)
PY
}

# The store is the caller's directory rather than the default one under $HOME, which is
# what lets a persistent runner keep its checkpoints from run to run. Every command the
# bundle runs below reads it from here.
export HF_HUB_CACHE="$STORE_DIR"

echo "=== launcher check ==="
# First command a user types, with nothing added for it.
if ! real_env "$LAUNCHER" models list > "$OUT/models.txt" 2>&1; then
  cat "$OUT/models.txt"; report "$FAIL" "bundle launcher failed"; exit 1
fi
head -n1 "$OUT/models.txt"

echo "=== import checks ==="
if ! bundle_env "$PY" -c "import torch; print('torch', torch.__version__)" > "$OUT/torch.txt" 2>&1; then
  cat "$OUT/torch.txt"; report "$FAIL" "torch import failed"; exit 1
fi
cat "$OUT/torch.txt"
bundle_env "$PY" -c "import thenoise; print('thenoise import OK')" || { report "$FAIL" "thenoise import failed"; exit 1; }

echo "=== GPU check ==="
if ! bundle_env "$PY" -c "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() > 0; print('GPU', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))" > "$OUT/gpu.txt" 2>&1; then
  cat "$OUT/gpu.txt"; report "$FAIL" "no usable GPU"; exit 1
fi
cat "$OUT/gpu.txt"

echo "=== triton kernels ==="
# Cold cache and no compiler in the environment: the first launch has to
# build the HIP glue and the kernels from what the bundle carries alone.
mkdir -p "$CACHE/kernels-triton"
if ! env -u CC -u CXX \
        LD_LIBRARY_PATH="$LIBDIRS" \
        TRITON_CACHE_DIR="$CACHE/kernels-triton" \
        "$PY" "$SCRIPT_DIR/triton_smoke.py" > "$OUT/triton.txt" 2>&1; then
  cat "$OUT/triton.txt"; report "$FAIL" "bundle triton kernels did not run"; exit 1
fi
cat "$OUT/triton.txt"

echo "=== download $RECIPE ==="
# Idempotent: what the store has is not fetched again.
if ! real_env "$LAUNCHER" models download "$RECIPE"; then
  report "$FAIL" "model download failed"; exit 1
fi

echo "=== run one generation ==="
started=$(date +%s)
if ! real_env timeout 1800 "$LAUNCHER" generate --recipe "$RECIPE" \
    --prompt "a fox walking in the snow" --steps 8 --guidance-scale 1 \
    --width 256 --height 256 \
    --out "$OUT/qualification.png" > "$OUT/generate.log" 2>&1; then
  tail -40 "$OUT/generate.log"
  report "$FAIL" "generation failed"
  exit 1
fi
seconds=$(( $(date +%s) - started ))
tail -15 "$OUT/generate.log"
if [ ! -s "$OUT/qualification.png" ]; then
  report "$FAIL" "no output PNG produced"
  exit 1
fi
echo "output PNG: $(du -h "$OUT/qualification.png" | cut -f1) in ${seconds}s (cold caches)"

TARGET=$(bundle_env "$PY" - <<'PY_TARGET'
import torch
if torch.version.hip:
    print(getattr(torch.cuda.get_device_properties(0), 'gcnArchName', 'ROCm').split(':')[0])
elif torch.version.cuda:
    print('CUDA ' + torch.version.cuda)
else:
    raise RuntimeError('Neither ROCm nor CUDA PyTorch')
PY_TARGET
)
report "$PASS" "bundle qualified on $TARGET (launcher + imports + GPU + $RECIPE generation in ${seconds}s)"
echo "=== qualification PASS ==="
