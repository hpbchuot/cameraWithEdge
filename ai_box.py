#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ── ARM/Qualcomm TLS fix — must be before ANY torch/ultralytics import ────────
import ctypes, glob as _glob
for _so in sorted(_glob.glob(
        "/usr/local/lib/python*/dist-packages/torch.libs/libgomp*.so*")):
    try:
        ctypes.CDLL(_so)
        break
    except OSError:
        pass
# ─────────────────────────────────────────────────────────────────────────────
"""
ai_box.py — One-shot inference script for the Qualcomm AI Box.

Each execution:
  1. Captures one frame from the camera
  2. Runs YOLO OBB inference
  3. Saves annotated image + JSON locally
  4. Sends both to the PC receiver (pc_receiver.py)
  5. Exits

Trigger from outside (PLC, cron, shell script, etc.):
    python ai_box.py

Copy to the AI box along with:
    best.onnx          (or best.pt)
    calibration.npz
    homography.npz
"""

import base64
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests
from ultralytics import YOLO

# ═══════════════════════════ CONFIGURATION ══════════════════════════════════
MODEL_PATH      = "best.onnx"      # .onnx recommended for Qualcomm; or best.pt
CALIB_FILE      = "calibration.npz"
HOMOGRAPHY_FILE = "homography.npz"

CAMERA_INDEX    = 0
CAM_ID          = str(CAMERA_INDEX)
FRAME_WIDTH     = 2448
FRAME_HEIGHT    = 2048

INFER_IMGSZ     = 1024
INFER_CONF      = 0.25

PC_IP           = "192.168.1.100"  # ← your PC's IP address
PC_PORT         = 5050

RESULT_DIR      = "results"
# ════════════════════════════════════════════════════════════════════════════


def load_calibration():
    K = dist = H = None
    if Path(CALIB_FILE).exists():
        d    = np.load(CALIB_FILE)
        K    = d["K"]
        dist = d["dist"]
    if Path(HOMOGRAPHY_FILE).exists():
        H = np.load(HOMOGRAPHY_FILE)["H"]
    return K, dist, H


def px_to_mm(corner_pts, K, dist, H):
    pts     = corner_pts.reshape(-1, 1, 2).astype(np.float32)
    pts_und = cv2.undistortPoints(pts, K, dist, P=K)
    pts_mm  = cv2.perspectiveTransform(pts_und, H).reshape(-1, 2)
    (cx, cy), (w, h), angle = cv2.minAreaRect(pts_mm)
    if w < h:
        w, h  = h, w
        angle = (angle + 90) if angle < 0 else (angle - 90)
    return float(w), float(h), float(angle), (float(cx), float(cy))


def run_inference(model, image, K, dist, H):
    t0      = time.perf_counter()
    results = model(image, verbose=False, imgsz=INFER_IMGSZ, conf=INFER_CONF)
    elapsed = (time.perf_counter() - t0) * 1000

    detections = []
    if results[0].obb is not None:
        obb   = results[0].obb
        xywhr = obb.xywhr.cpu().numpy()
        boxes = obb.xyxyxyxy.cpu().numpy()
        confs = obb.conf.cpu().numpy()

        for i in range(len(xywhr)):
            cx, cy, w, h, angle_rad = xywhr[i]
            angle_deg = math.degrees(float(angle_rad))
            pts = boxes[i].reshape(-1, 2).astype(np.float32)

            w_mm = h_mm = ang_mm = cx_mm = cy_mm = None
            if K is not None and H is not None:
                try:
                    w_mm, h_mm, ang_mm, (cx_mm, cy_mm) = px_to_mm(pts, K, dist, H)
                except Exception:
                    pass

            detections.append({
                "id":         i + 1,
                "confidence": round(float(confs[i]), 2),
                "center_px":  [round(float(cx), 1), round(float(cy), 1)],
                "size_px":    [round(float(w),  1), round(float(h),  1)],
                "angle_deg":  round(angle_deg, 2),
                "center_mm":  [round(cx_mm, 1), round(cy_mm, 1)] if cx_mm is not None else None,
                "size_mm":    [round(w_mm,  2), round(h_mm,  2)] if w_mm  is not None else None,
                "angle_mm":   round(ang_mm, 2)                   if ang_mm is not None else None,
                "_pts":       pts,
            })

    return detections, elapsed


def annotate(image, detections):
    img = image.copy()
    for det in detections:
        pts = det["_pts"].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], True, (0, 255, 0), 2)

        cx, cy = int(det["center_px"][0]), int(det["center_px"][1])
        cv2.circle(img, (cx, cy), 5, (0, 0, 255), -1)

        if det["size_mm"] is not None:
            w, h   = det["size_mm"]
            ang    = det["angle_mm"]
            label  = f"#{det['id']} {w:.1f}x{h:.1f}mm {ang:.1f}deg [{det['confidence']:.2f}]"
        else:
            w, h   = det["size_px"]
            ang    = det["angle_deg"]
            label  = f"#{det['id']} {w:.0f}x{h:.0f}px {ang:.1f}deg [{det['confidence']:.2f}]"

        cv2.putText(img, label, (cx - 60, cy - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    cv2.putText(img, f"Nails: {len(detections)}", (12, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    return img


def build_json(detections, elapsed_ms, timestamp, image_filename):
    use_mm = bool(detections and detections[0]["center_mm"] is not None)
    unit   = "mm" if use_mm else "px"

    nails = []
    for d in detections:
        nails.append({
            "id":         d["id"],
            "center_mm":  d["center_mm"],
            "size_mm":    d["size_mm"],
            # "confidence": d["confidence"],
        })

    centers    = [d["center_mm"] if use_mm else d["center_px"] for d in detections]
    robot_path = sorted(centers, key=lambda p: (p[0], p[1]))

    return {
        "timestamp":       timestamp.strftime("%H:%M:%S"),
        "date":            timestamp.strftime("%Y-%m-%d"),
        "cam_id":          CAM_ID,
        "process_time_ms": round(elapsed_ms, 1),
        "total_nails":     len(detections),
        "image_file":      image_filename,
        "unit":            unit,
        "nails":           nails,
        "robot_path":      robot_path,
    }


def send_to_pc(json_data, image_path):
    url = f"http://{PC_IP}:{PC_PORT}/result"
    try:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()
        payload = {**json_data, "image_b64": img_b64}
        r = requests.post(url, json=payload, timeout=30)
        if r.status_code == 200:
            print("✅ Sent to PC successfully")
        else:
            print(f"⚠️  PC returned HTTP {r.status_code}")
    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot reach PC at {PC_IP}:{PC_PORT} — saved locally only")
    except Exception as e:
        print(f"❌ Send error: {e}")


def main():
    timestamp = datetime.now()
    print(f"[{timestamp.strftime('%H:%M:%S')}] ai_box starting...")

    # Load model
    print(f"Loading model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH, task="obb")

    # Load calibration
    K, dist, H = load_calibration()
    print(f"Calibration: {'✅' if K is not None else '❌'}  "
          f"Homography: {'✅' if H is not None else '❌'}  "
          f"Mode: {'mm' if H is not None else 'px'}")

    # Capture
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    if not cap.isOpened():
        print("❌ Cannot open camera")
        sys.exit(1)

    # Allow camera to warm up (skip first few frames)
    for _ in range(3):
        cap.read()

    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        print("❌ Camera capture failed")
        sys.exit(1)

    print("📸 Captured — running inference...")

    # Inference
    detections, elapsed_ms = run_inference(model, frame, K, dist, H)
    print(f"🔹 {len(detections)} nails detected in {elapsed_ms:.1f} ms")

    # Save results
    os.makedirs(RESULT_DIR, exist_ok=True)
    fname     = timestamp.strftime("result_%Y%m%d_%H%M%S_%f")
    img_path  = os.path.join(RESULT_DIR, fname + ".png")
    json_path = os.path.join(RESULT_DIR, fname + ".json")

    annotated = annotate(frame, detections)
    cv2.imwrite(img_path, annotated)

    json_data = build_json(detections, elapsed_ms, timestamp,
                           os.path.basename(img_path))
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    print(f"📄 Image : {img_path}")
    print(f"📋 JSON  : {json_path}")

    # Send to PC
    send_to_pc(json_data, img_path)
    print("Done.")


if __name__ == "__main__":
    main()
