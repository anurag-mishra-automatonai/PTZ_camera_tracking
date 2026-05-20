"""
bench_yolo_only.py — pure YOLO detection benchmark on the live RTSP stream.

What this measures
------------------
Per-frame inference latency of `model(frame)` only. No tracker, no display,
no PTZ commands, no threading. The frame source is the live RTSP stream so
the numbers reflect real-world pipeline (RTSP gap + inference), not
synthetic tight-loop best case.

What you'll see
---------------
For each (model, imgsz, fp16) combo:
  - median / mean / p90 / p99 / max inference time in ms
  - effective FPS (computed from wall-clock, includes RTSP gaps)
  - detection count per frame (sanity: did YOLO see anything?)

Two run modes
-------------
Single combo:
    python bench_yolo_only.py --model yolo11s.pt --imgsz 640 --fp16 false

Sweep all 12 combos (n/s/m × 480/640 × FP32/FP16):
    python bench_yolo_only.py --sweep

Important: with RTSP, frames arrive ~12 fps. 500 frames takes ~40 seconds
per combo. Full sweep = ~9-10 minutes. Hold the scene roughly steady during
the sweep so detection counts are comparable across combos.
"""

import argparse
import os
import statistics
import time
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
import requests
from requests.auth import HTTPDigestAuth
import urllib3
import xml.etree.ElementTree as ET

urllib3.disable_warnings()

# ── Camera config (matches your other debug scripts) ─────────────────────────
IP        = os.getenv("CAMERA_IP",       "192.168.0.88")
USERNAME  = os.getenv("CAMERA_USERNAME", "admin")
PASSWORD  = os.getenv("CAMERA_PASSWORD", "qwerty12@")

SOAP_URL  = f"https://{IP}/onvif/device_service"
AUTH      = HTTPDigestAuth(USERNAME, PASSWORD)
HEADERS   = {"Content-Type": "application/soap+xml"}

# ── Benchmark defaults ───────────────────────────────────────────────────────
TRACK_CLASS = int(os.getenv("TRACK_CLASS", "0"))   # 0=person, 39=bottle, 4=airplane
YOLO_CONF   = float(os.getenv("YOLO_CONF", "0.20"))
WARMUP_FRAMES = 20
DEFAULT_BENCH_FRAMES = 500

# ── Sweep combos ─────────────────────────────────────────────────────────────
# 3 models × 2 imgsz × 2 fp16 = 12 combos.
SWEEP_MODELS = [
    os.getenv("BENCH_MODEL_N", "/home/anuragmishra/Anurag/Flight_detection/yolo11n.pt"),
    os.getenv("BENCH_MODEL_S", "/home/anuragmishra/Anurag/Flight_detection/yolo11s.pt"),
    os.getenv("BENCH_MODEL_M", "/home/anuragmishra/Anurag/Flight_detection/yolo11m.pt"),
]
SWEEP_IMGSZ  = [480, 640]
SWEEP_FP16   = [False, True]


# ── SOAP / RTSP plumbing (copied from your other debug scripts) ──────────────
def soap(body: str) -> str:
    envelope = f"""<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">
  <s:Body>{body}</s:Body>
</s:Envelope>"""
    r = requests.post(SOAP_URL, data=envelope, headers=HEADERS,
                      auth=AUTH, verify=False, timeout=8)
    return r.text


def get_token():
    resp = soap('<GetProfiles xmlns="http://www.onvif.org/ver10/media/wsdl"/>')
    root = ET.fromstring(resp)
    return root.findall(
        './/{http://www.onvif.org/ver10/media/wsdl}Profiles'
    )[0].attrib['token']


def get_rtsp_url(token):
    body = f"""<GetStreamUri xmlns="http://www.onvif.org/ver10/media/wsdl">
  <StreamSetup>
    <Stream xmlns="http://www.onvif.org/ver10/schema">RTP-Unicast</Stream>
    <Transport xmlns="http://www.onvif.org/ver10/schema"><Protocol>RTSP</Protocol></Transport>
  </StreamSetup>
  <ProfileToken>{token}</ProfileToken>
</GetStreamUri>"""
    resp = soap(body)
    uri = ET.fromstring(resp).find('.//{http://www.onvif.org/ver10/schema}Uri')
    return uri.text.replace("rtsp://", f"rtsp://{USERNAME}:{PASSWORD}@") if uri is not None else None


# ── Stats ────────────────────────────────────────────────────────────────────
def percentile(sorted_data: List[float], p: float) -> float:
    """Linear-interpolation percentile on a sorted list."""
    if not sorted_data:
        return 0.0
    if len(sorted_data) == 1:
        return sorted_data[0]
    idx = (len(sorted_data) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(sorted_data) - 1)
    frac = idx - lo
    return sorted_data[lo] * (1 - frac) + sorted_data[hi] * frac


def summarize(name: str, samples_ms: List[float], frame_count: int,
              wall_seconds: float, det_counts: List[int]) -> dict:
    if not samples_ms:
        return {"name": name, "error": "no samples"}
    s = sorted(samples_ms)
    # Sum of every model() call's duration. This is what the old benchmark
    # called "Total Inference Time" — useful for the inference-only FPS.
    total_inference_sec = sum(samples_ms) / 1000.0
    total_detections = sum(det_counts)
    return {
        "name": name,
        "frames": frame_count,
        "total_runtime_sec": wall_seconds,          # wall-clock first→last frame
        "total_inference_sec": total_inference_sec, # sum of model() calls
        "median_ms": statistics.median(s),
        "mean_ms": statistics.mean(s),
        "p90_ms": percentile(s, 0.90),
        "p99_ms": percentile(s, 0.99),
        "max_ms": s[-1],
        "min_ms": s[0],
        "stdev_ms": statistics.stdev(s) if len(s) > 1 else 0.0,
        # Two different "FPS" numbers — they answer different questions.
        # See print_single_run() for the explanation.
        "inference_fps": frame_count / total_inference_sec if total_inference_sec > 0 else 0,
        "wall_fps":     frame_count / wall_seconds       if wall_seconds       > 0 else 0,
        "avg_detections": statistics.mean(det_counts) if det_counts else 0,
        "total_detections": total_detections,
    }


# ── Single benchmark run ─────────────────────────────────────────────────────
def benchmark_one(model_path: str, imgsz: int, fp16: bool, cap,
                  frames_to_measure: int) -> Optional[dict]:
    """
    Run one (model, imgsz, fp16) combination on `frames_to_measure` live frames.

    Returns a stats dict, or None if model load failed.
    """
    label = f"{os.path.basename(model_path)}@{imgsz}@{'fp16' if fp16 else 'fp32'}"
    print(f"\n── {label} ──")

    if not os.path.isfile(model_path):
        print(f"   ❌ Model file missing: {model_path}")
        return None

    # Load model. We import inside the function so a missing ultralytics
    # gives a clear error here rather than at script import time.
    from ultralytics import YOLO
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   loading {model_path}...")
    model = YOLO(model_path)
    model.to(device)

    # FP16 path. Ultralytics has had subtle bugs with the `half=True` predict
    # argument across versions, so we use the more explicit route: convert
    # the underlying torch model with .half(). Note: only meaningful on GPU.
    if fp16:
        if device != "cuda":
            print(f"   ⚠️  FP16 requested but device is {device}; skipping FP16 conversion")
        else:
            try:
                model.model.half()
                print(f"   model converted to FP16")
            except Exception as e:
                print(f"   ⚠️  FP16 conversion failed: {e}. Falling back to FP32.")
                fp16 = False

    # Warmup. CUDA JIT-compiles kernels on first inference — that takes
    # 100-500ms which would corrupt the first samples if we kept them.
    print(f"   warming up ({WARMUP_FRAMES} dummy inferences)...")
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    for _ in range(WARMUP_FRAMES):
        model(dummy, imgsz=imgsz, conf=YOLO_CONF, classes=[TRACK_CLASS], verbose=False)

    # Drain any stale frames RTSP has buffered. Without this, the first
    # few benchmark frames are old and may have wildly different scene
    # content than the rest.
    print(f"   draining RTSP buffer...")
    for _ in range(5):
        cap.read()

    # The actual measurement loop. We time each model() call individually
    # and separately track the wall-clock from first to last call (which
    # includes RTSP frame-gap time — useful for the effective FPS metric).
    print(f"   measuring {frames_to_measure} frames live...")
    samples_ms: List[float] = []
    det_counts: List[int] = []
    loop_start = time.perf_counter()
    failed_reads = 0

    while len(samples_ms) < frames_to_measure:
        ret, frame = cap.read()
        if not ret:
            failed_reads += 1
            if failed_reads > 50:
                print(f"   ⚠️  too many RTSP read failures, aborting")
                return None
            time.sleep(0.02)
            continue

        t0 = time.perf_counter()
        results = model(frame, imgsz=imgsz, conf=YOLO_CONF,
                        classes=[TRACK_CLASS], verbose=False)
        t1 = time.perf_counter()
        samples_ms.append((t1 - t0) * 1000)
        det_counts.append(len(results[0].boxes))

        # Lightweight progress dots so the user knows it's alive
        if len(samples_ms) % 100 == 0:
            print(f"     {len(samples_ms)}/{frames_to_measure} "
                  f"(median so far: {statistics.median(samples_ms):.1f}ms)")

    loop_seconds = time.perf_counter() - loop_start
    stats = summarize(label, samples_ms, frames_to_measure, loop_seconds, det_counts)
    stats["model"] = os.path.basename(model_path)
    stats["imgsz"] = imgsz
    stats["fp16"] = fp16
    return stats


# ── Output ───────────────────────────────────────────────────────────────────
def print_single_run(stats: dict) -> None:
    if not stats or "error" in stats:
        print(f"  result: {stats.get('error', 'no data')}")
        return
    print()
    print(f"   ========== BENCHMARK RESULTS ==========")
    # Top block: the four headline numbers from your old benchmark format,
    # using the same labels so the output is directly comparable.
    print(f"   Processed Frames       : {stats['frames']}")
    print(f"   Total Runtime          : {stats['total_runtime_sec']:.2f} sec")
    print(f"   Total Inference Time   : {stats['total_inference_sec']:.2f} sec")
    print(f"   Average Latency        : {stats['mean_ms']:.2f} ms/frame")
    print(f"   Average FPS (inference): {stats['inference_fps']:.2f}")
    print(f"   Total Persons Detected : {stats['total_detections']}")
    print()
    # Extended block: percentiles + the alternative FPS view. These are
    # the new diagnostics the old benchmark didn't have.
    print(f"   ──── Latency distribution (ms) ────")
    print(f"   median:                  {stats['median_ms']:6.1f}")
    print(f"   mean:                    {stats['mean_ms']:6.1f}")
    print(f"   p90:                     {stats['p90_ms']:6.1f}")
    print(f"   p99:                     {stats['p99_ms']:6.1f}")
    print(f"   max:                     {stats['max_ms']:6.1f}")
    print(f"   min:                     {stats['min_ms']:6.1f}")
    print(f"   stdev:                   {stats['stdev_ms']:6.1f}")
    print()
    print(f"   ──── FPS views ────")
    print(f"   Inference-only FPS:      {stats['inference_fps']:6.2f}   "
          f"(what YOLO is theoretically capable of, ignoring RTSP gaps)")
    print(f"   Wall-clock FPS:          {stats['wall_fps']:6.2f}   "
          f"(what the pipeline actually delivers, RTSP-gated)")
    gap_pct = 0
    if stats['inference_fps'] > 0:
        gap_pct = (1 - stats['wall_fps'] / stats['inference_fps']) * 100
    print(f"   Gap (idle waiting):     {gap_pct:6.1f}%   "
          f"(time spent NOT inferencing — RTSP, overhead)")
    print()
    print(f"   Avg detections / frame:  {stats['avg_detections']:6.2f}")


def print_sweep_table(results: List[dict]) -> None:
    """Comparison table for sweep mode."""
    print()
    print("=" * 110)
    print(f"SWEEP RESULTS  (sorted by median inference time)")
    print("=" * 110)
    valid = [r for r in results if r and "error" not in r]
    if not valid:
        print("  No valid results.")
        return

    # Sort by median, fastest first
    valid.sort(key=lambda r: r["median_ms"])

    print(f"{'Model':<14} {'imgsz':>5} {'fp16':>5}  "
          f"{'median':>7} {'p90':>6} {'p99':>6} {'max':>6}  "
          f"{'inf FPS':>7} {'wall FPS':>8}  {'gap%':>5}  {'det/f':>5} {'tot det':>7}")
    print("─" * 110)
    for r in valid:
        gap_pct = 0
        if r['inference_fps'] > 0:
            gap_pct = (1 - r['wall_fps'] / r['inference_fps']) * 100
        print(f"{r['model']:<14} {r['imgsz']:>5} {str(r['fp16']):>5}  "
              f"{r['median_ms']:>5.1f}ms {r['p90_ms']:>4.1f}ms "
              f"{r['p99_ms']:>4.1f}ms {r['max_ms']:>4.1f}ms  "
              f"{r['inference_fps']:>7.1f} {r['wall_fps']:>8.1f}  "
              f"{gap_pct:>4.0f}%  {r['avg_detections']:>5.2f} {r['total_detections']:>7d}")
    print()

    best = valid[0]
    print(f"Fastest median:    {best['model']} @ {best['imgsz']} fp16={best['fp16']} → {best['median_ms']:.1f}ms")

    # FP16 vs FP32 paired comparison
    pairs = {}
    for r in valid:
        key = (r['model'], r['imgsz'])
        pairs.setdefault(key, {})[r['fp16']] = r['median_ms']
    fp16_savings = []
    for (m, sz), v in pairs.items():
        if True in v and False in v:
            saving = v[False] - v[True]
            pct = (saving / v[False]) * 100 if v[False] else 0
            fp16_savings.append((m, sz, saving, pct))
    if fp16_savings:
        print(f"\nFP16 vs FP32 savings (median):")
        for m, sz, saving, pct in fp16_savings:
            print(f"   {m} @ {sz}:  {saving:+.1f}ms ({pct:+.1f}%)")

    print()
    print("Reading the table:")
    print("  - 'inf FPS'  = inference-only FPS, frames / sum(model() durations).")
    print("                 What YOLO is theoretically capable of on your GPU.")
    print("  - 'wall FPS' = real-world end-to-end FPS, frames / wall-clock.")
    print("                 What your pipeline actually delivers, RTSP gaps included.")
    print("  - 'gap%'     = (inf_fps - wall_fps) / inf_fps. The fraction of time")
    print("                 NOT spent inferencing. High gap% means RTSP / overhead")
    print("                 is your bottleneck, not YOLO. If gap% stays ~50% across")
    print("                 every row, faster YOLO will NOT make the pipeline faster.")


# ── Main ─────────────────────────────────────────────────────────────────────
def open_camera():
    """Connect to camera and return an opened cv2.VideoCapture."""
    print("🔌 Connecting to camera...")
    token = get_token()
    rtsp_url = get_rtsp_url(token)
    print(f"   token: {token}")

    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError("Could not open RTSP stream")
    print("✅ RTSP stream open")
    return cap


def main():
    parser = argparse.ArgumentParser(description="Pure YOLO detection latency benchmark on live RTSP")
    parser.add_argument("--model", default="yolo11s.pt", help="Path to a single .pt model")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--fp16", choices=["true", "false"], default="false",
                        help="Use FP16 inference")
    parser.add_argument("--frames", type=int, default=DEFAULT_BENCH_FRAMES,
                        help=f"Frames to measure per run (default {DEFAULT_BENCH_FRAMES})")
    parser.add_argument("--sweep", action="store_true",
                        help="Run all 12 combos (n/s/m × 480/640 × fp32/fp16)")
    args = parser.parse_args()

    print("=" * 70)
    print("YOLO-ONLY LATENCY BENCHMARK  (live RTSP)")
    print("=" * 70)
    print(f"  CUDA available:    {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU:               {torch.cuda.get_device_name(0)}")
    print(f"  TRACK_CLASS:       {TRACK_CLASS}  (0=person, 39=bottle, 4=airplane)")
    print(f"  YOLO_CONF:         {YOLO_CONF}")
    print(f"  Frames per run:    {args.frames}")
    print(f"  Mode:              {'SWEEP (12 combos)' if args.sweep else 'single combo'}")

    if args.sweep:
        eta_sec = 12 * (args.frames / 12 + 10)  # ~12 fps RTSP + 10s overhead per run
        print(f"  Est. total time:   ~{int(eta_sec / 60)} min (RTSP-paced)")
        print()
        print("  Hold the scene roughly steady during the sweep so detection")
        print("  counts are comparable across combos.")

    cap = open_camera()

    try:
        if args.sweep:
            results = []
            n_total = len(SWEEP_MODELS) * len(SWEEP_IMGSZ) * len(SWEEP_FP16)
            i = 0
            for model_path in SWEEP_MODELS:
                for imgsz in SWEEP_IMGSZ:
                    for fp16 in SWEEP_FP16:
                        i += 1
                        print(f"\n[{i}/{n_total}]", end="")
                        stats = benchmark_one(model_path, imgsz, fp16, cap, args.frames)
                        if stats:
                            results.append(stats)
            print_sweep_table(results)
        else:
            stats = benchmark_one(args.model, args.imgsz, args.fp16 == "true",
                                  cap, args.frames)
            print_single_run(stats)
    finally:
        cap.release()
        print("\nDone.")


if __name__ == "__main__":
    main()