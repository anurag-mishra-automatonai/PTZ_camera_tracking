#!/usr/bin/env bash
# ───────────────────────────────────────────────────────────────────────────
#  Convenience launcher for the NATIVE (non-Docker) run.
#  Creates/uses a venv, installs deps, and runs the chosen script.
#
#  Usage:
#     ./run.sh                 # runs app/track.py
#     ./run.sh reid            # runs app/05_reid_track.py
#     ./run.sh debug-onvif     # runs debug/01_camera.py (PTZ-only sanity test)
#     ./run.sh debug-keys      # runs debug/02_keys_camera.py (keyboard + feed)
# ───────────────────────────────────────────────────────────────────────────
set -e
cd "$(dirname "$0")"

VENV=".venv"
if [ ! -d "$VENV" ]; then
  echo "[setup] creating venv..."
  python3 -m venv "$VENV"
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  pip install --upgrade pip
  echo "[setup] installing torch (CUDA 12.6)..."
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
  echo "[setup] installing requirements..."
  pip install -r requirements.txt
else
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
fi

# Load .env if present so YOLO_MODEL etc. are set
if [ -f .env ]; then
  set -a; # shellcheck disable=SC1091
  source .env; set +a
fi

case "${1:-track}" in
  track)        cd app   && exec python3 track.py ;;
  reid)         cd app   && exec python3 05_reid_track.py ;;
  debug-onvif)  cd debug && exec python3 01_camera.py ;;
  debug-keys)   cd debug && exec python3 02_keys_camera.py ;;
  *) echo "Unknown target: $1  (use: track | reid | debug-onvif | debug-keys)"; exit 1 ;;
esac
