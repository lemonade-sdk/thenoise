#!/usr/bin/env bash
# qualify_thenoise.sh — GPU smoke test for a portable thenoise bundle.
#
# Runs on a real Strix Halo / Strix Point box (gfx1151) or NVIDIA GPU. Verifies
# the bundle imports, sees the GPU, fetches the Anima recipe, and runs one real
# generation end-to-end. Writes a small JSON report.
#
# Usage: qualify_thenoise.sh --root <bundle_root> --store-dir <dir>
#                           [--out <report.json>] [--recipe <name>]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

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
SP="$(echo "$ROOT"/lib/python3.*/site-packages)"
OUT="$(dirname "$REPORT")"
mkdir -p "$OUT"
PASS=0; FAIL=1

env_setup() {
  for libdir in "$SP"/_rocm_sdk_*/lib "$SP"/torch/lib; do
    [ -d "$libdir" ] && LD_LIBRARY_PATH="${libdir}:${LD_LIBRARY_PATH:-}"
  done
  if [ -d "$SP/_rocm_sdk_core/lib/llvm/lib" ]; then
    LD_LIBRARY_PATH="$SP/_rocm_sdk_core/lib/llvm/lib:${LD_LIBRARY_PATH:-}"
  fi
  export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
  # upload-artifact drops the +x bit and unversioned .so symlinks; restore them.
  chmod +x "$ROOT"/bin/* 2>/dev/null || true
  chmod +x "$SP/_rocm_sdk_core/lib/llvm/bin/"clang* 2>/dev/null || true
  local ROCM_LIB="$SP/_rocm_sdk_core/lib"
  local lib link name
  for lib in "$ROCM_LIB"/*.so.*; do
    [ -e "$lib" ] || continue
    name="$(basename "$lib")"; link="$ROCM_LIB/${name%%.*}.so"
    if [ ! -e "$link" ]; then ln -sf "$name" "$link"; fi
  done
}

report() { # report <status> <msg>
  python3 - "$REPORT" "$1" "$2" <<'PY'
import json, sys
json.dump({"status": sys.argv[2], "message": sys.argv[3]}, open(sys.argv[1], "w"), indent=2)
PY
}

env_setup

# The store is the caller's directory rather than the default one under $HOME, which is
# what lets a persistent runner keep its checkpoints from run to run. Every command the
# bundle runs below reads it from here.
export HF_HUB_CACHE="$STORE_DIR"

echo "=== import checks ==="
if ! "$PY" -c "import torch; print('torch', torch.__version__)" > "$OUT/torch.txt" 2>&1; then
  cat "$OUT/torch.txt"; report "$FAIL" "torch import failed"; exit 1
fi
cat "$OUT/torch.txt"
"$PY" -c "import thenoise; print('thenoise import OK')" || { report "$FAIL" "thenoise import failed"; exit 1; }

echo "=== GPU check ==="
if ! "$PY" -c "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() > 0; print('GPU', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))" > "$OUT/gpu.txt" 2>&1; then
  cat "$OUT/gpu.txt"; report "$FAIL" "no usable GPU"; exit 1
fi
cat "$OUT/gpu.txt"

echo "=== download $RECIPE ==="
# Idempotent: what the store has is not fetched again.
if ! "$ROOT/bin/thenoise" models download "$RECIPE"; then
  # "not in the store" is several states with different fixes — entry absent, entry
  # dangling, marked known-absent, bytes here with only the snapshot entry missing —
  # and this store goes with the workdir, so write down which it was. --repair is the
  # one call that relinks a blob that is already here, since `models download` skips a
  # component the hub's preview calls cached; the retry then decides what to report.
  "$PY" "$HERE/probe_store.py" --store-dir "$STORE_DIR" --recipe "$RECIPE" --repair 2>&1 \
    | tee "$(dirname "$REPORT")/store-probe.log" || true
  if ! "$ROOT/bin/thenoise" models download "$RECIPE"; then
    report "$FAIL" "model download failed"; exit 1
  fi
  echo "=== download OK after the probe ==="
fi

echo "=== run one generation ==="
if ! timeout 1800 "$ROOT/bin/thenoise" generate --recipe "$RECIPE" \
    --prompt "a fox walking in the snow" --steps 8 --guidance-scale 1 \
    --width 256 --height 256 \
    --out "$OUT/qualification.png" > "$OUT/generate.log" 2>&1; then
  tail -40 "$OUT/generate.log"
  report "$FAIL" "generation failed"
  exit 1
fi
tail -15 "$OUT/generate.log"
if [ ! -s "$OUT/qualification.png" ]; then
  report "$FAIL" "no output PNG produced"
  exit 1
fi
echo "output PNG: $(du -h "$OUT/qualification.png" | cut -f1)"

TARGET=$("$PY" - <<'PY_TARGET'
import torch
if torch.version.hip:
    print(getattr(torch.cuda.get_device_properties(0), 'gcnArchName', 'ROCm').split(':')[0])
elif torch.version.cuda:
    print('CUDA ' + torch.version.cuda)
else:
    raise RuntimeError('Neither ROCm nor CUDA PyTorch')
PY_TARGET
)
report "$PASS" "bundle qualified on $TARGET (imports + GPU + $RECIPE generation OK)"
echo "=== qualification PASS ==="
