#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_once.py — One-shot capture + YOLO OBB inference on the PC.

Captures one frame from the Hikrobot camera, runs inference,
saves annotated image + JSON to RESULT_DIR, then exits.

Usage:
    python run_once.py
    python run_once.py --model best.pt          # force PyTorch
    python run_once.py --image path/to/img.png  # skip camera, use file
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# ═══════════════════════════ CONFIGURATION ══════════════════════════════════
RESULT_DIR      = "results"
CALIB_FILE      = "calibration.npz"
HOMOGRAPHY_FILE = "homography.npz"

INFER_IMGSZ     = 1024
INFER_CONF      = 0.25

# Camera settings (used when --image is NOT given)
CAM_WIDTH       = 2448
CAM_HEIGHT      = 2048
CAM_EXPOSURE_US = 10000.0
CAM_GAIN_DB     = 1.0
# ════════════════════════════════════════════════════════════════════════════


# ── Model selection ──────────────────────────────────────────────────────────
def find_model():
    """Return best.engine if present and valid, otherwise best.pt."""
    for name in ("best.engine", "best.pt", "last.pt"):
        p = Path(name)
        if p.exists() and p.stat().st_size > 0:
            return str(p)
    sys.exit("No model file found (best.engine / best.pt / last.pt).")


def load_model(path):
    print(f"Loading model: {path}")
    model = YOLO(path, task="obb")
    if not path.endswith(".engine"):
        model.to("cuda")
    return model


# ── Calibration ──────────────────────────────────────────────────────────────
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


# ── Camera capture ───────────────────────────────────────────────────────────
def capture_from_hikrobot():
    try:
        from hik_cam import capture_once
        print("Capturing from Hikrobot camera...")
        frame, _ = capture_once(
            save_image=False,
            exposure_us=CAM_EXPOSURE_US,
            gain_db=CAM_GAIN_DB,
        )
        return frame
    except Exception as e:
        sys.exit(f"Camera capture failed: {e}")


def capture_from_file(path):
    frame = cv2.imread(path)
    if frame is None:
        sys.exit(f"Cannot read image: {path}")
    print(f"Loaded image: {path}")
    return frame


# ── Inference ────────────────────────────────────────────────────────────────
def run_inference(model, frame, K, dist, H, conf=INFER_CONF):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    t0      = time.perf_counter()
    results = model(rgb, verbose=False, imgsz=INFER_IMGSZ, conf=conf)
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


# ── Annotate ─────────────────────────────────────────────────────────────────
def annotate(frame, detections):
    img = frame.copy()
    for det in detections:
        pts = det["_pts"].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], True, (0, 255, 0), 2)

        cx, cy = int(det["center_px"][0]), int(det["center_px"][1])
        cv2.circle(img, (cx, cy), 5, (0, 0, 255), -1)

        if det["size_mm"] is not None:
            w, h  = det["size_mm"]
            ang   = det["angle_mm"]
            label = f"#{det['id']} {w:.2f}x{h:.2f}mm {ang:.2f}deg [{det['confidence']:.2f}]"
        else:
            w, h  = det["size_px"]
            ang   = det["angle_deg"]
            label = f"#{det['id']} {w:.2f}x{h:.2f}px {ang:.2f}deg [{det['confidence']:.2f}]"

        cv2.putText(img, label, (cx - 60, cy - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    cv2.putText(img, f"Nails: {len(detections)}", (12, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    return img


# ── JSON builder ─────────────────────────────────────────────────────────────
def build_json(detections, elapsed_ms, timestamp, image_filename, model_path):
    nails = [{k: v for k, v in d.items() if k != "_pts"} for d in detections]

    centers    = [d["center_mm"] if d["center_mm"] else d["center_px"] for d in detections]
    robot_path = sorted(centers, key=lambda p: (p[0], p[1]))

    return {
        "timestamp":       timestamp.strftime("%H:%M:%S"),
        "date":            timestamp.strftime("%Y-%m-%d"),
        "process_time_ms": round(elapsed_ms, 1),
        "model":           os.path.basename(model_path),
        "total_nails":     len(detections),
        "image_file":      image_filename,
        "unit":            "mm" if detections and detections[0]["center_mm"] else "px",
        "nails":           nails,
        "robot_path":      robot_path,
    }


# ── Print results ─────────────────────────────────────────────────────────────
def print_results(data):
    sep = "=" * 52
    print(f"\n{sep}")
    print(f"  Nails detected : {data['total_nails']}")
    print(f"  Process time   : {data['process_time_ms']} ms")
    print(f"  Unit           : {data['unit']}")
    print(f"  Model          : {data['model']}")
    print(sep)

    for nail in data["nails"]:
        print(f"\n  Nail #{nail['id']}  conf={nail['confidence']:.2f}")
        if data["unit"] == "mm" and nail.get("center_mm"):
            cx, cy = nail["center_mm"]
            w,  h  = nail["size_mm"]
            ang    = nail["angle_mm"]
            print(f"    Center : ({cx}, {cy}) mm")
            print(f"    Size   : {w} x {h} mm")
            print(f"    Angle  : {ang}°")
        else:
            cx, cy = nail["center_px"]
            w,  h  = nail["size_px"]
            ang    = nail["angle_deg"]
            print(f"    Center : ({cx}, {cy}) px")
            print(f"    Size   : {w} x {h} px")
            print(f"    Angle  : {ang}°")

    if data["robot_path"]:
        print(f"\n  Robot path ({len(data['robot_path'])} points):")
        for i, pt in enumerate(data["robot_path"]):
            print(f"    Step {i+1}: {pt}")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="One-shot YOLO OBB inference")
    parser.add_argument("--model", default=None,
                        help="Model path (default: auto-select best.engine or best.pt)")
    parser.add_argument("--image", default=None,
                        help="Input image path (skip camera capture)")
    parser.add_argument("--conf",  type=float, default=INFER_CONF,
                        help=f"Confidence threshold (default: {INFER_CONF})")
    args = parser.parse_args()

    conf = args.conf

    timestamp = datetime.now()
    print(f"[{timestamp.strftime('%H:%M:%S')}] run_once starting...")

    model_path = args.model or find_model()
    model      = load_model(model_path)

    K, dist, H = load_calibration()
    print(f"Calibration: {'OK' if K is not None else 'none'}  "
          f"Homography: {'OK' if H is not None else 'none'}  "
          f"Mode: {'mm' if H is not None else 'px'}")

    frame = capture_from_file(args.image) if args.image else capture_from_hikrobot()

    print("Running inference...")
    detections, elapsed_ms = run_inference(model, frame, K, dist, H, conf)
    print(f"{len(detections)} nail(s) detected in {elapsed_ms:.1f} ms")

    os.makedirs(RESULT_DIR, exist_ok=True)
    fname     = timestamp.strftime("result_%Y%m%d_%H%M%S_%f")
    img_path  = os.path.join(RESULT_DIR, fname + ".png")
    json_path = os.path.join(RESULT_DIR, fname + ".json")

    annotated = annotate(frame, detections)
    cv2.imwrite(img_path, annotated)

    json_data = build_json(detections, elapsed_ms, timestamp,
                           os.path.basename(img_path), model_path)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    print(f"Image : {img_path}")
    print(f"JSON  : {json_path}")

    print_results(json_data)


if __name__ == "__main__":
    main()
