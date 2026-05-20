# ───────────────────────────────────────────────────────────────────────────
#  PTZ Tracking — GPU-enabled image.
#
#  Base: NVIDIA CUDA 12.6 runtime (matches the host torch cu126 wheels).
#  Models are NOT baked in — mount them at runtime to keep the image small.
#
#  This is a GUI app (OpenCV windows + keyboard). To see the window you must
#  forward the host X11 display into the container (see README "Docker (GUI)").
# ───────────────────────────────────────────────────────────────────────────
FROM nvidia/cuda:12.6.2-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System libraries:
#   ffmpeg + libGL/glib  -> OpenCV video decode + cv2.imshow GUI
#   libsm6/libxext6/...   -> X11 GUI surface for the window
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev \
        ffmpeg \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install torch with the CUDA 12.6 wheel index FIRST so the CPU-only PyPI
# build never gets pulled in as an ultralytics dependency.
RUN pip3 install --upgrade pip && \
    pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126

COPY requirements.txt .
RUN pip3 install -r requirements.txt

# Copy the application code (app/ and debug/). Models/.env are mounted, not copied.
COPY app/   ./app/
COPY debug/ ./debug/
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# Default model location (override with -e YOLO_MODEL=... or .env)
ENV YOLO_MODEL=/models/yolo11s.pt
# Set REQUIRE_GPU=1 to make the container REFUSE to run on CPU (fail fast if
# you forgot --gpus all). Leave unset to allow a slow CPU fallback.
ENV REQUIRE_GPU=0

WORKDIR /app/app

# entrypoint runs the GPU preflight, then execs the CMD below.
ENTRYPOINT ["/entrypoint.sh"]

# Default: run the main tracker. Override with `docker run ... python3 05_reid_track.py`
CMD ["python3", "track.py"]
