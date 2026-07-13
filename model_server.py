#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
model_server.py — Load model + camera once, serve inference over HTTP.

Start this ONCE and leave it running:
    python model_server.py

Then trigger captures from another terminal:
    python capture_infer.py
"""

import base64
import json
import math
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# ══════════════════════════ CONFIGURATION ════════════════════════════════════
SERVER_PORT     = 7070
CALIB_FILE      = "calibration.npz"
HOMOGRAPHY_FILE = "homography.npz"
INFER_IMGSZ     = 1024
INFER_CONF      = 0.25
RESULT_DIR      = "results"

CAM_INDEX       = 0
CAM_ID          = str(CAM_INDEX)   # camera identifier sent in every JSON result
CAM_WIDTH       = 2448
CAM_HEIGHT      = 2048
CAM_EXPOSURE_US = 10000.0
CAM_GAIN_DB     = 1.0
# ═════════════════════════════════════════════════════════════════════════════


def find_model():
    for name in ("best.engine", "best.pt", "last.pt"):
        p = Path(name)
        if p.exists() and p.stat().st_size > 0:
            return str(p)
    raise FileNotFoundError("No model file found (best.engine / best.pt / last.pt).")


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


def run_inference(model, bgr_image, K, dist, H, conf):
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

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


def annotate(bgr_image, detections):
    img = bgr_image.copy()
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


def build_payload(bgr, detections, elapsed_ms, capture_ms=0.0):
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
    annotated  = annotate(bgr, detections)

    return {
        "cam_id":          CAM_ID,
        "capture_time_ms": round(capture_ms, 1),
        "process_time_ms": round(elapsed_ms, 1),
        "total_nails":     len(detections),
        "unit":            unit,
        "nails":           nails,
        "robot_path":      robot_path,
        "image_b64":       base64.b64encode(
            cv2.imencode(".png", annotated)[1].tobytes()
        ).decode(),
    }


# ── HTTP handler ──────────────────────────────────────────────────────────────
class _Handler(BaseHTTPRequestHandler):
    """
    GET  /status   → {"status":"ready", "model":"...", "mode":"mm|px", "camera":"ok|none"}

    POST /capture  → grab from the initialized HikCamera, run inference
                     Returns JSON with capture_time_ms + process_time_ms + image_b64

    POST /infer    → body is raw image bytes (PNG/JPG), run inference only
                     Returns JSON with process_time_ms + image_b64
    """

    # ── helpers ───────────────────────────────────────────────────────────────
    def _respond_json(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def _conf(self):
        return float(self.headers.get("X-Conf", INFER_CONF))

    # ── GET /status ───────────────────────────────────────────────────────────
    def do_GET(self):
        if self.path == "/status":
            self._respond_json(200, {
                "status": "ready",
                "model":  self.server.model_name,
                "mode":   "mm" if self.server.H is not None else "px",
                "camera": "ok" if self.server.cam is not None else "none",
            })
        else:
            self.send_response(404)
            self.end_headers()

    # ── POST /capture  or  POST /infer ────────────────────────────────────────
    def do_POST(self):
        try:
            if self.path == "/capture":
                self._handle_capture()
            elif self.path == "/infer":
                self._handle_infer()
            else:
                self.send_response(404)
                self.end_headers()
        except Exception as e:
            self._respond_json(500, {"error": str(e)})
            print(f"  ERROR: {e}")

    def _handle_capture(self):
        cam = self.server.cam
        if cam is None:
            raise RuntimeError("Camera not initialized on server")

        t0         = time.perf_counter()
        bgr        = cam.read()
        capture_ms = (time.perf_counter() - t0) * 1000

        if bgr is None:
            raise RuntimeError("Camera returned no frame")

        detections, elapsed_ms = run_inference(
            self.server.model, bgr,
            self.server.K, self.server.dist, self.server.H,
            self._conf(),
        )
        payload = build_payload(bgr, detections, elapsed_ms, capture_ms)
        self._respond_json(200, payload)
        print(f"  capture {capture_ms:.1f} ms  |  infer {elapsed_ms:.1f} ms  |  {len(detections)} nail(s)")

    def _handle_infer(self):
        length    = int(self.headers.get("Content-Length", 0))
        img_bytes = self.rfile.read(length)
        arr       = np.frombuffer(img_bytes, dtype=np.uint8)
        bgr       = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Cannot decode image")

        detections, elapsed_ms = run_inference(
            self.server.model, bgr,
            self.server.K, self.server.dist, self.server.H,
            self._conf(),
        )
        payload = build_payload(bgr, detections, elapsed_ms)
        self._respond_json(200, payload)
        print(f"  infer {elapsed_ms:.1f} ms  |  {len(detections)} nail(s)")

    def log_message(self, *args):
        pass


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 52)
    print("  model_server.py — YOLO OBB inference server")
    print("=" * 52)

    # Load model
    model_path = find_model()
    print(f"Loading model : {model_path}")
    model = YOLO(model_path, task="obb")
    if not model_path.endswith(".engine"):
        model.to("cuda")

    # Warm-up
    dummy = np.zeros((INFER_IMGSZ, INFER_IMGSZ, 3), dtype=np.uint8)
    model(dummy, verbose=False, imgsz=INFER_IMGSZ, conf=INFER_CONF)
    print("Model warm-up done.")

    # Calibration
    K, dist, H = load_calibration()
    print(f"Calibration   : {'OK' if K is not None else 'none'}  "
          f"Homography : {'OK' if H is not None else 'none'}  "
          f"Mode: {'mm' if H is not None else 'px'}")

    # Camera — init once, keep streaming
    cam = None
    try:
        from hik_cam import HikCamera
        print(f"Opening camera index {CAM_INDEX}...")
        cam = HikCamera(
            index=CAM_INDEX,
            frame_width=CAM_WIDTH,
            frame_height=CAM_HEIGHT,
            exposure_us=CAM_EXPOSURE_US,
            gain_db=CAM_GAIN_DB,
        ).open().start()
        # Wait for first frame
        for _ in range(20):
            if cam.read() is not None:
                break
            time.sleep(0.1)
        print("Camera ready.")
    except Exception as e:
        print(f"Camera init failed ({e}) — /capture endpoint disabled.")

    os.makedirs(RESULT_DIR, exist_ok=True)

    server = HTTPServer(("127.0.0.1", SERVER_PORT), _Handler)
    server.model      = model
    server.model_name = os.path.basename(model_path)
    server.K          = K
    server.dist       = dist
    server.H          = H
    server.cam        = cam

    print(f"\nListening on http://127.0.0.1:{SERVER_PORT}")
    print("Run  python capture_infer.py  to capture and infer.")
    print("Press Ctrl+C to stop.\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        if cam is not None:
            cam.stop()
        print("Done.")


if __name__ == "__main__":
    main()
