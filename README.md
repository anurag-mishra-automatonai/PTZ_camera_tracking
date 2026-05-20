# Flight Detection PTZ Tracker

Production-ready bundle for ONVIF PTZ camera tracking using RTSP capture, YOLO detection, BoT-SORT identity tracking, adaptive zoom, ROI filtering, and automatic return-to-home behavior.

The recommended production entry point is:

```bash
python 08_home_updated_code.py
```

## What Is Included

| Path | Purpose |
| --- | --- |
| `08_home_updated_code.py` | Latest runtime script. Supports TensorRT `.engine` models and ONVIF Preset 1 custom home behavior. |
| `07_reid_engine.py` | TensorRT/PyTorch ReID tracking script using manual BoT-SORT for `.engine` models. |
| `05_reid_track.py` | PyTorch `.pt` tracking script using Ultralytics `model.track()`. |
| `home_position.py`, `track_helpers.py` | PTZ home-position persistence and ONVIF AbsoluteMove helpers. |
| `roi.py` | Region-of-interest loading, saving, and detection filtering. |
| `tracker_state.py` | Stable target-ID selection and coast/reacquire behavior. |
| `lost_home_timer.py` | Single-shot lost-target return-home timer. |
| `steering.py` | Smooth pan/tilt control law. |
| `botsort.yaml` | Active BoT-SORT tracker config copied from `files_6/botsort.yaml`. |
| `bytetrack.yaml` | Optional ByteTrack comparison config. |
| `home.json` | Custom PTZ home coordinates. |
| `models/` | YOLO `.pt`, `.onnx`, and TensorRT `.engine` model artifacts. |
| `reference/` | Preserved reference configs/tests from the source folders. |

## Model Assets

| Model | Size | Notes |
| --- | ---: | --- |
| `models/yolo26m.engine` | 47 MB | Default for `08_home_updated_code.py`; fastest path, but TensorRT engines are GPU/CUDA/TensorRT specific. |
| `models/yolo11s.engine` | 23 MB | Smaller TensorRT engine alternative. |
| `models/yolo26m.pt` | 43 MB | Portable PyTorch model; useful if the engine cannot load on a new machine. |
| `models/yolo11s.pt` | 19 MB | Smaller PyTorch fallback used by `05_reid_track.py`. |
| `models/yolo11n.pt`, `models/yolo26n.pt` | 5 MB each | Lightweight fallback models. |
| `models/yolo26n-cls.pt` | 5.6 MB | Classifier artifact; not referenced by the current runtime scripts. |
| `models/*.onnx` | 37-79 MB | Export/intermediate artifacts; useful for rebuilding TensorRT engines. |

If a `.engine` file fails to load in production, rebuild it on the deployment machine or run with a `.pt` model by setting `YOLO_MODEL=./models/yolo26m.pt`.

## Configuration

Copy `.env.example` to `.env` and set the real camera values:

```bash
cp .env.example .env
```

Required values:

```bash
CAMERA_IP=192.168.0.88
CAMERA_USERNAME=admin
CAMERA_PASSWORD=change-me
```

Common runtime tuning:

| Variable | Default | Meaning |
| --- | --- | --- |
| `YOLO_MODEL` | `./models/yolo26m.engine` | Model path. Use `.engine` for TensorRT or `.pt` for PyTorch. |
| `TRACKER_YAML` | `./botsort.yaml` | Tracker config path. Keep this explicit. |
| `TRACK_CLASS` | `0` | COCO class ID. Common values: `0=person`, `4=airplane`, `39=bottle`. |
| `YOLO_CONF` | `0.20` | Detection confidence threshold. |
| `YOLO_IMGSZ` | `640` | Inference image size. |
| `TRACKER_COAST_FRAMES` | `150` | Frames to wait before releasing a missing track ID. |
| `LOST_HOME_SECONDS` | `10.0` | Seconds without a confirmed lock before returning home. |
| `TRACK_SPD_MIN/MAX` | `0.05/0.30` | Smooth steering speed range. |
| `PAN_DIR`, `TILT_DIR` | `-1`, `+1` | Flip if the camera moves in the wrong direction. |

`roi.json` is created when you press `I` and drag an ROI on the live window. It is intentionally ignored by Git because it is site/runtime-specific.

## Local Setup

```bash
cd flight_detection_github_ready_final
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
python 08_home_updated_code.py
```

The app opens an OpenCV window. Click the window before using keyboard controls.

## Keyboard Controls

| Key | Action |
| --- | --- |
| `T` | Toggle tracking on/off. |
| `W/S/A/D` | Manual tilt/pan. |
| `Z/X` | Zoom in/out. |
| `SPACE` | Stop PTZ motion. |
| `H` | Go to ONVIF factory home. |
| `G` | Save current position as custom home preset. |
| `J` | Go to custom home preset. |
| `P` | Print current PTZ position. |
| `I` | Toggle ROI selection mode. |
| `C` | Clear ROI. |
| `Q` | Quit. |

## Docker

Build:

```bash
docker build -t flight-detection-ptz .
```

Run with NVIDIA GPU and X11 display access:

```bash
xhost +local:docker
docker run --rm --gpus all --network host \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  --env-file .env \
  flight-detection-ptz
```

For server/headless deployment, the current scripts still use `cv2.imshow()` and keyboard input. Convert the display loop to a service loop before running without a GUI.

## Tests

```bash
pytest test_steering.py reference/test_lost_home_timer.py reference/test_tracker_state.py
```

## GitHub Push

The model files are tracked with Git LFS via `.gitattributes`.

```bash
cd flight_detection_github_ready_final
git init
git lfs install
git add .
git commit -m "Initial production bundle"
git branch -M main
git remote add origin git@github.com:<your-user>/<your-repo>.git
git push -u origin main
```

Do not commit `.env`. Keep real camera credentials in deployment secrets or environment variables.

## Production Notes

- This bundle's copied scripts read camera credentials from environment variables; the original source folder was not modified.
- `08_home_updated_code.py` is the best production candidate among the supplied scripts.
- TensorRT `.engine` files are not generally portable across GPU/TensorRT/CUDA environments.
- The active `botsort.yaml` is from `files_6`, because it has thresholds and ReID settings that better match the low-confidence PTZ tracking comments.
- Review third-party dependency licenses before commercial deployment; the `ultralytics` package is distributed under AGPL-3.0.
