# PTZ Airplane / Object Tracker

Real-time PTZ camera tracking: a threaded pipeline reads an ONVIF RTSP stream,
runs YOLO + BoT-SORT on the GPU, and drives the camera (pan / tilt / zoom) to
keep a chosen target centered. Includes manual keyboard control, a region-of-
interest filter, custom home positions, and auto-return-home on target loss.

> Built and tested on a **Quadro T1000 (4 GB), CUDA 12.6**, Ubuntu 22.04.

---

## ⚠️ Read this before you push to GitHub

The camera **IP, username and password are currently hard-coded** at the top of
`app/track.py`, `app/05_reid_track.py`, `debug/01_camera.py`, and
`debug/02_keys_camera.py`:

```python
IP = "192.168.0.88"
USERNAME = "admin"
PASSWORD = "qwerty12@"
```

The code was intentionally left unmodified for this release. **Before pushing to a
PUBLIC repo, do one of:**
1. Make the GitHub repo **private**, or
2. Replace those literals with environment-variable reads and put real values in
   `.env` (which is gitignored).

`.env`, model weights (`*.pt`), and site-specific config (`home.json`, `roi.json`)
are all gitignored, so nothing else leaks.

---

## What's in here

```
ptz_tracker_deploy/
├── app/                      # the application (copied verbatim, unmodified)
│   ├── track.py              # MAIN tracker — stock YOLO (person/bottle/etc.)
│   ├── 05_reid_track.py      # same, tuned for a custom model + ID display
│   ├── steering.py           # pan/tilt control law (the anti-oscillation curve)
│   ├── tracker_state.py      # "lock one ID, coast through occlusion" policy
│   ├── lost_home_timer.py    # auto return-home after N seconds with no target
│   ├── roi.py                # region-of-interest detection filter
│   ├── home_position.py      # custom home (home.json) load/save + ONVIF XML
│   ├── track_helpers.py      # ONVIF AbsoluteMove / GetStatus wrappers
│   ├── botsort.yaml          # BoT-SORT tracker config (default)
│   ├── bytetrack.yaml        # ByteTrack tracker config (alternative)
│   └── home.json.example     # template for your runway/home position
├── debug/                    # standalone hardware sanity-check scripts
│   ├── 01_camera.py          # ONVIF PTZ-only: sweeps L/R/U/D + zoom (no ML, no GUI window control)
│   └── 02_keys_camera.py     # RTSP feed + WASD keyboard control (no ML)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── run.sh                    # native launcher (creates venv, installs, runs)
└── README.md
```

### Which file do I run?

| Goal | Run |
|---|---|
| Camera doesn't move at all — is ONVIF even working? | `debug/01_camera.py` |
| ONVIF works — can I drive it with WASD + see the feed? | `debug/02_keys_camera.py` |
| Full tracking with a stock COCO model (person/bottle) | `app/track.py` |
| Full tracking with my custom-trained model + ID display | `app/05_reid_track.py` |

**Debug-first workflow:** if tracking misbehaves, drop down to `01_camera.py`
(pure PTZ) then `02_keys_camera.py` (PTZ + video). If those work, the problem is
in the ML/tracking layer, not the camera or network.

---

## Prerequisites

- NVIDIA GPU + driver (tested: driver 580, CUDA 12.6)
- Python 3.10–3.13
- A reachable ONVIF PTZ camera on the same network
- A YOLO model file (`.pt`) — **not included** (see below)
- A display (this is a GUI app — it opens an OpenCV window)

### Get a model (weights are never committed)

```bash
mkdir -p models
# Option A — a stock Ultralytics model (auto-downloads on first use too):
#   just set YOLO_MODEL=yolo11s.pt and Ultralytics fetches it.
# Option B — your own trained weights:
cp /path/to/your/best.pt models/yolo11s.pt
```

---

## Option 1 — Native run (recommended for this GUI app)

This is the simplest path because the app needs a display and direct LAN access
to the camera.

```bash
cd ptz_tracker_deploy

# one-time: config
cp .env.example .env
#   edit .env -> set YOLO_MODEL to your .pt path

# run (run.sh creates a venv, installs torch+deps, then launches)
chmod +x run.sh
./run.sh track          # main tracker
# ./run.sh reid         # custom-model variant
# ./run.sh debug-onvif  # PTZ sanity test
# ./run.sh debug-keys   # feed + keyboard test
```

Manual install (if you prefer not to use `run.sh`):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
cd app && YOLO_MODEL=../models/yolo11s.pt python3 track.py
```

Verify the GPU is actually being used:
```bash
python3 -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## Option 2 — Docker (GPU + GUI)

Docker here is mainly for reproducibility. Because it's a GUI app, you must
forward the host's X11 display.

```bash
# one-time host setup
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
xhost +local:docker          # allow the container to draw on your screen

# config + model
cp .env.example .env          # edit YOLO_MODEL=/models/yolo11s.pt
mkdir -p models && cp /path/to/best.pt models/yolo11s.pt

# build + run
docker compose up --build
```

To run the custom-model variant instead, edit the `command:` line in
`docker-compose.yml` to `python3 05_reid_track.py`.

Raw `docker run` equivalent (no compose):

```bash
docker build -t ptz-tracker .
xhost +local:docker
docker run --rm -it \
  --gpus all \
  --network host \
  -e DISPLAY=$DISPLAY \
  -e YOLO_MODEL=/models/yolo11s.pt \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v $(pwd)/models:/models:ro \
  ptz-tracker python3 track.py
```

> **No display on the deploy server?** A pure-headless run won't show the OpenCV
> window, but tracking + PTZ still work. For a true headless deployment you'd
> remove the `cv2.imshow`/`waitKey` calls — ask before doing that, since it
> changes the code.

---

## Controls (click the video window first)

| Key | Action |
|---|---|
| `T` | Toggle tracking ON / OFF |
| `W A S D` | Manual tilt / pan |
| `Z` / `X` | Zoom in / out |
| `SPACE` | Stop |
| `H` | Go to ONVIF home (camera-stored) |
| `G` | Go to custom home (`home.json`) |
| `P` | Print current PTZ position (to fill `home.json`) |
| `R` | Save current position as new custom home |
| `I` | ROI mode — then drag the mouse to select a region |
| `C` | Clear ROI |
| `Q` | Quit |

**Set your runway/home once:** aim the camera, press `P`, copy the printed
`{"pan":..,"tilt":..,"zoom":..}` into `app/home.json` (use `home.json.example`
as the template), or just press `R` to save it automatically.

---

## Configuration

All tuning is via environment variables (see `.env.example` for the full list).
The most common ones:

| Variable | Meaning | Default |
|---|---|---|
| `YOLO_MODEL` | path to `.pt` weights | `/models/yolo11s.pt` |
| `TRACK_CLASS` | COCO class id (0=person, 39=bottle, 4=airplane) | `0` |
| `YOLO_CONF` | detection confidence | `0.35` |
| `YOLO_IMGSZ` | inference resolution | `640` |
| `DEAD_ZONE` | no-move zone around frame center | `0.05` |
| `TRACK_SPD_MAX` | max pan/tilt speed (lower = less overshoot) | `0.18` |
| `STEERING_CURVE` | 1=linear, 2=quadratic (gentler) | `2.0` |
| `PAN_DIR` / `TILT_DIR` | flip sign if a direction is reversed | `-1` / `1` |
| `LOST_HOME_SECONDS` | idle time before auto return-home | `10.0` |

---

## Troubleshooting

| Symptom | Check |
|---|---|
| `cv2.imshow` error "not implemented" | you have `opencv-python-headless`; install `opencv-python` |
| GPU shows ~250 MB used (model on CPU) | torch is the CPU build — reinstall with the cu126 index |
| Camera never moves | run `debug/01_camera.py` — isolates ONVIF from the ML layer |
| Video lags behind reality | already mitigated by the threaded grabber; lower `YOLO_IMGSZ` |
| Camera oscillates / overshoots | raise `STEERING_CURVE` to 3.0 or lower `TRACK_SPD_MAX` |
| Pan/tilt goes wrong direction | flip `PAN_DIR` / `TILT_DIR` |
| Docker window doesn't appear | run `xhost +local:docker` on the host first |

---

## Deployment checklist (local → client)

1. `debug/01_camera.py` moves the camera ✅
2. `debug/02_keys_camera.py` shows feed + WASD works ✅
3. `app/track.py` tracks a person/bottle locally ✅
4. Set the client's camera IP/credentials, runway `home.json`, and `TRACK_CLASS`
5. Swap `YOLO_MODEL` to the airplane model and run `app/05_reid_track.py`
