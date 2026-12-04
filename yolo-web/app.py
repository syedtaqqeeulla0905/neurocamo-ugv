"""
YOLOv8-Nano Baseline Dashboard (Laptop GPU)
===========================================
Standalone Flask server running Ultralytics YOLOv8-Nano on the laptop GPU
with real-time NVML hardware power telemetry, live webcam, image upload,
and the same curated camouflage test samples as NeuroCamo SNN.
"""

from __future__ import annotations

import base64
import os
import sys
import threading
import time
import traceback
import uuid

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
NEUROCAMO_WEB = os.path.join(PROJECT_ROOT, "neurocamo-web")
NEUROCAMO_ROOT = os.path.join(PROJECT_ROOT, "neurocamo")
SAMPLES_DIR = os.path.join(NEUROCAMO_WEB, "static", "samples")
TEST_IMAGE_DIR = os.path.join(PROJECT_ROOT, "test_image")

if NEUROCAMO_WEB not in sys.path:
    sys.path.insert(0, NEUROCAMO_WEB)

from power_monitor import PowerMonitor

HOST = os.environ.get("YOLO_HOST", "0.0.0.0")
PORT = int(os.environ.get("YOLO_PORT", "8081"))
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".avif"}

CURATED_SAMPLES = [
    {"id": "camo_marine", "title": "Marine Batfish (Benthic Camo)", "category": "Marine Camouflage", "source": "samples", "file": "camo_batfish.jpg"},
    {"id": "camo_chameleon", "title": "Arboreal Chameleon", "category": "Reptile Concealment", "source": "test_image", "file": "chameleon-camouflage-photograph.webp"},
    {"id": "camo_sniper_1", "title": "Tactical Ghillie Sniper", "category": "Military Camouflage", "source": "test_image", "file": "IMG_0978.JPG (1).jpeg"},
    {"id": "camo_sniper_2", "title": "Woodland Recon Operative", "category": "Tactical Concealment", "source": "test_image", "file": "IMG_0977.JPG.jpeg"},
    {"id": "camo_soldier_1", "title": "Concealed Ground Observer", "category": "Tactical Concealment", "source": "test_image", "file": "IMG_0986.JPG.jpeg"},
    {"id": "non_camo_scene", "title": "Negative Control: Urban Environment", "category": "Non-Camouflage", "source": "samples", "file": "ordinary_scene.jpg"},
    {"id": "non_camo_field", "title": "Negative Control: Open Field", "category": "Non-Camouflage", "source": "test_image", "file": "4.jpeg"},
]

app = Flask(__name__, static_folder="static", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


@app.after_request
def add_no_cache_headers(resp):
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ACCELERATOR = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

YOLO_PATH = os.path.join(NEUROCAMO_ROOT, "checkpoints", "yolov8n.pt")
if not os.path.exists(YOLO_PATH):
    YOLO_PATH = os.path.join(PROJECT_ROOT, "yolov8n.pt")

print("=" * 68)
print("  YOLOv8-NANO BASELINE DASHBOARD (LAPTOP GPU)")
print("=" * 68)
YOLO_MODEL = YOLO(YOLO_PATH)
_dummy = np.zeros((128, 128, 3), dtype=np.uint8)
YOLO_MODEL(_dummy, verbose=False, device=DEVICE)
if torch.cuda.is_available():
    torch.cuda.synchronize()
print(f"  [READY] YOLOv8-Nano loaded on {ACCELERATOR} ({DEVICE})")

POWER_MONITOR = PowerMonitor()
_live_boot = POWER_MONITOR.read_live()
print(f"  [READY] Power Telemetry: {_live_boot['source']} [{'ESTIMATED' if _live_boot['is_estimated'] else 'MEASURED HARDWARE'}]")
print("=" * 68)

_bench_lock = threading.Lock()


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _encode_jpg(bgr: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")


def _run_yolo_once(bgr: np.ndarray, conf: float) -> tuple[dict, float]:
    _sync_cuda()
    t0 = time.perf_counter()
    res = YOLO_MODEL(bgr, conf=conf, verbose=False, device=DEVICE)[0]
    _sync_cuda()
    lat_ms = (time.perf_counter() - t0) * 1000.0

    annotated = res.plot()
    n_boxes = len(res.boxes)
    detections = []
    for b in res.boxes:
        c_id = int(b.cls[0])
        c_conf = float(b.conf[0])
        detections.append({
            "class": YOLO_MODEL.names[c_id],
            "conf": round(c_conf * 100.0, 1),
            "xyxy": [round(float(v), 1) for v in b.xyxy[0].tolist()],
        })

    if n_boxes == 0:
        cv2.putText(
            annotated,
            f"YOLOv8-Nano: 0 OBJECTS (CONF >= {int(conf * 100)}%)",
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (60, 70, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            "Conventional dense CNN missed camouflaged target",
            (20, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (190, 190, 210),
            1,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            annotated,
            f"YOLOv8-Nano: {n_boxes} OBJECT(S) DETECTED",
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )

    h, w = bgr.shape[:2]
    gflops = max(4.2, min(14.8, round(8.70 * ((w * h) / (640.0 * 640.0)), 2)))
    theo_mj = round((gflops * 1e9 * 4.6 * 1e-12) * 1000.0, 2)

    payload = {
        "boxes_count": n_boxes,
        "detections": detections,
        "conf_threshold": conf,
        "status": f"{n_boxes} OBJECT(S) DETECTED" if n_boxes > 0 else f"0 OBJECTS (CONF >= {int(conf * 100)}%)",
        "latency_ms": round(lat_ms, 1),
        "gflops": gflops,
        "theoretical_energy_mj": theo_mj,
        "result_png": _encode_jpg(annotated, 85),
    }
    return payload, lat_ms


def _run_yolo_benchmark(bgr: np.ndarray, filename: str, conf: float, is_live: bool = False) -> dict:
    h, w = bgr.shape[:2]
    max_dim = 640 if is_live else 1280
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    input_png = _encode_jpg(bgr, 80 if is_live else 85)

    if is_live:
        det, lat_ms = _run_yolo_once(bgr, conf)
        snap = POWER_MONITOR.read_live()
        watts = float(snap["watts"])
        return {
            "filename": filename,
            "image_size": [bgr.shape[1], bgr.shape[0]],
            "input_png": input_png,
            **det,
            "avg_watts": round(watts, 2),
            "peak_watts": round(watts, 2),
            "energy_per_inf_mj": round(watts * lat_ms, 2),
            "source": snap["source"],
            "is_estimated": snap["is_estimated"],
            "trace": [],
        }

    session_id = f"yolo_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
    latencies: list[float] = []
    with _bench_lock:
        try:
            POWER_MONITOR.start_session(session_id, image_name=filename, initial_phase="idle_baseline")
            time.sleep(0.4)

            # Ramp GPU clocks up to steady-state before sampling sustained YOLOv8 load
            t_ramp = time.perf_counter()
            while (time.perf_counter() - t_ramp) < 0.45:
                YOLO_MODEL(bgr, conf=conf, verbose=False, device=DEVICE)
                _sync_cuda()

            POWER_MONITOR.set_phase("yolo_inference")
            t_start = time.perf_counter()
            det, lat0 = _run_yolo_once(bgr, conf)
            latencies.append(lat0)

            while (time.perf_counter() - t_start) < 2.0 or len(latencies) < 10:
                _sync_cuda()
                t1 = time.perf_counter()
                YOLO_MODEL(bgr, conf=conf, verbose=False, device=DEVICE)
                _sync_cuda()
                latencies.append((time.perf_counter() - t1) * 1000.0)

            POWER_MONITOR.set_phase("post_idle")
            time.sleep(0.4)

            mean_lat = sum(latencies) / len(latencies)
            rec = POWER_MONITOR.stop_session(
                phase_run_stats={
                    "snn_inference": {"runs": 0, "mean_latency_ms": 0.0},
                    "yolo_inference": {"runs": len(latencies), "mean_latency_ms": mean_lat},
                }
            )
        except Exception:
            POWER_MONITOR.abort_session()
            raise

    summary = rec["summary"]
    yp = summary["phases"]["yolo_inference"]
    trace = [
        {"t": round(float(s["elapsed_s"]), 3), "w": round(float(s["watts"]), 3), "phase": s["phase"]}
        for s in rec.get("samples", [])
    ]
    return {
        "filename": filename,
        "image_size": [bgr.shape[1], bgr.shape[0]],
        "input_png": input_png,
        **det,
        "latency_ms": round(float(yp["mean_latency_ms"]), 1),
        "avg_watts": round(float(yp["avg_watts"]), 2),
        "peak_watts": round(float(yp["peak_watts"]), 2),
        "energy_per_inf_mj": round(float(yp["energy_per_inference_mj"]), 2),
        "runs": len(latencies),
        "source": summary["source"],
        "is_estimated": summary["is_estimated"],
        "trace": trace,
    }


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/status")
def status():
    snap = POWER_MONITOR.read_live()
    return jsonify({
        "model": "YOLOv8-Nano",
        "device": DEVICE,
        "accelerator": ACCELERATOR,
        "watts": snap["watts"],
        "source": snap["source"],
        "is_estimated": snap["is_estimated"],
    })


@app.get("/api/samples")
def samples():
    items = []
    for s in CURATED_SAMPLES:
        base = SAMPLES_DIR if s["source"] == "samples" else TEST_IMAGE_DIR
        if os.path.exists(os.path.join(base, s["file"])):
            items.append({**s, "thumb_url": f"/api/sample_img/{s['source']}/{s['file']}"})
    return jsonify({"samples": items})


@app.get("/api/sample_img/<source>/<path:filename>")
def sample_img(source: str, filename: str):
    base = SAMPLES_DIR if source == "samples" else TEST_IMAGE_DIR
    return send_from_directory(base, filename)


@app.get("/api/detect_sample/<sample_id>")
def detect_sample(sample_id: str):
    target = next((s for s in CURATED_SAMPLES if s["id"] == sample_id), None)
    if not target:
        return jsonify({"error": f"Unknown sample: {sample_id}"}), 404
    base = SAMPLES_DIR if target["source"] == "samples" else TEST_IMAGE_DIR
    path = os.path.join(base, target["file"])
    bgr = cv2.imread(path)
    if bgr is None:
        return jsonify({"error": "Failed to read sample image"}), 500
    conf = max(0.05, min(0.95, request.args.get("conf", 0.15, type=float)))
    try:
        return jsonify(_run_yolo_benchmark(bgr, target["file"], conf=conf, is_live=False))
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.post("/api/detect")
def detect_upload():
    upload = request.files.get("image")
    if not upload or not upload.filename:
        return jsonify({"error": "No image provided"}), 400
    ext = os.path.splitext(upload.filename)[1].lower()
    if ext not in ALLOWED_EXT:
        return jsonify({"error": f"Unsupported file type: {ext}"}), 415
    raw = np.frombuffer(upload.read(), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify({"error": "Could not decode image"}), 400
    conf = max(0.05, min(0.95, float(request.form.get("conf", 0.15))))
    is_live = str(request.form.get("is_live", "0")).lower() in ("1", "true")
    try:
        return jsonify(_run_yolo_benchmark(bgr, os.path.basename(upload.filename), conf=conf, is_live=is_live))
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print(f"\n  [YOLO DASHBOARD READY] Open in browser: http://127.0.0.1:{PORT}\n")
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
