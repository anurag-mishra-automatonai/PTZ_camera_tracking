#!/usr/bin/env bash
# ───────────────────────────────────────────────────────────────────────────
#  Container entrypoint — GPU preflight, THEN run whatever CMD was given.
#
#  Why this exists:
#    The app auto-falls-back to CPU if no GPU is visible. That's safe but
#    SILENT — if you forgot `--gpus all`, you'd run at ~2 fps without noticing.
#    This script makes the GPU situation loud and, optionally, fatal.
#
#  Behavior:
#    - Always prints whether CUDA is visible + the device name.
#    - If REQUIRE_GPU=1 and no GPU is visible -> exit 1 with a clear message
#      (so a misconfigured `docker run` fails fast instead of crawling on CPU).
#    - Otherwise -> hand off to the container CMD unchanged.
#
#  This does NOT modify the application code. It only inspects torch and
#  then `exec`s the real command.
# ───────────────────────────────────────────────────────────────────────────
set -e

echo "──────────────────────────────────────────────"
echo "  GPU preflight"
echo "──────────────────────────────────────────────"

# Ask torch what it sees. Exit code: 0 = CUDA available, 1 = not.
# Disable -e around this: a non-zero exit here is information, not a failure.
set +e
GPU_INFO="$(python3 - <<'PY'
import sys
try:
    import torch
    if torch.cuda.is_available():
        print(f"CUDA available  |  {torch.cuda.get_device_name(0)}  |  "
              f"{torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB  |  "
              f"torch {torch.__version__}")
        sys.exit(0)
    else:
        print(f"CUDA NOT available  |  torch {torch.__version__} (CPU mode)")
        sys.exit(1)
except Exception as e:
    print(f"torch import/inspect failed: {e}")
    sys.exit(2)
PY
)"
GPU_RC=$?
set -e

echo "  $GPU_INFO"

if [ "$GPU_RC" -eq 0 ]; then
    echo "  -> Running on GPU."
else
    echo "  -> GPU not visible to the container."
    echo "     Did you pass '--gpus all' and install nvidia-container-toolkit?"
    if [ "${REQUIRE_GPU:-0}" = "1" ]; then
        echo "  REQUIRE_GPU=1 set -> refusing to run on CPU. Exiting."
        echo "──────────────────────────────────────────────"
        exit 1
    fi
    echo "  REQUIRE_GPU not set -> continuing on CPU (will be slow)."
fi
echo "──────────────────────────────────────────────"

# Hand off to the container's CMD (e.g. `python3 track.py`)
exec "$@"
