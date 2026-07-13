#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vision_processor.py — YOLO/OpenCV processing and worker threads.

Provides:
    _px_to_mm()              — px → mm via lens-undistort + homography
    CameraCaptureThread      — QThread wrapping hik_cam.capture_once()
    AIProcessor              — QThread running YOLO OBB on a still image
    StreamThread             — QThread streaming live YOLO inference
    ResourceMonitorThread    — terminal CPU/RAM/GPU monitor (plain Thread)

No widgets here — only threads and pure processing functions.
The GUI imports thread classes from this module and wires their signals
to UI updates.
"""

import base64
import json
import math
import subprocess
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
import psutil
from PyQt5.QtCore import QThread, pyqtSignal

import hik_cam


# ───────────────────────────── CALIBRATION HELPER ───────────────────────────
def _px_to_mm(corner_pts, K, dist, H):
    """
    Convert 4 OBB corners (px) → real-world mm via lens undistort + homography.
    Returns (w_mm, h_mm, angle_deg, (cx_mm, cy_mm)).
    """
    pts     = corner_pts.reshape(-1, 1, 2).astype(np.float32)
    pts_und = cv2.undistortPoints(pts, K, dist, P=K)
    pts_mm  = cv2.perspectiveTransform(pts_und, H).reshape(-1, 2)
    rect    = cv2.minAreaRect(pts_mm)
    (cx, cy), (w, h), angle = rect
    if w < h:
        w, h = h, w
        angle = (angle + 90) if angle < 0 else (angle - 90)
    return float(w), float(h), float(angle), (float(cx), float(cy))


# ───────────────────────────── CAPTURE THREAD ───────────────────────────────
class CameraCaptureThread(QThread):
    """Single-shot capture from camera in a background thread."""
    finished = pyqtSignal(dict)

    def __init__(self, save_image=False):
        super().__init__()
        self._save = save_image

    def run(self):
        try:
            t0 = datetime.now()
            image, saved_path = hik_cam.capture_once(save_image=self._save)
            elapsed_ms = (datetime.now() - t0).total_seconds() * 1000
            self.finished.emit({
                "image":           image,
                "saved_path":      saved_path,
                "capture_time_ms": elapsed_ms,
                "timestamp":       datetime.now(),
            })
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.finished.emit({"error": str(e)})


# ───────────────────────────── AI PROCESSOR ─────────────────────────────────
class AIProcessor(QThread):
    """Run YOLO OBB on one image; emit annotated image + detection dicts."""
    finished = pyqtSignal(dict)

    def __init__(self, model, image, K=None, dist=None, H=None):
        super().__init__()
        self.model = model
        self.image = image
        self._K    = K
        self._dist = dist
        self._H    = H

    def run(self):
        try:
            t0 = datetime.now()
            results = self.model(self.image, verbose=False)

            detections = []
            if results[0].obb is not None:
                obb     = results[0].obb
                xywhr   = obb.xywhr.cpu().numpy()
                boxes   = obb.xyxyxyxy.cpu().numpy()
                confs   = obb.conf.cpu().numpy()
                cls_ids = obb.cls.cpu().numpy()

                for i in range(len(xywhr)):
                    cx, cy, w, h, angle_rad = xywhr[i]
                    angle_deg = math.degrees(float(angle_rad))
                    pts = boxes[i].reshape(-1, 2).astype(np.float32)

                    w_mm = h_mm = angle_mm = cx_mm = cy_mm = None
                    if self._K is not None and self._H is not None:
                        try:
                            w_mm, h_mm, angle_mm, (cx_mm, cy_mm) = \
                                _px_to_mm(pts, self._K, self._dist, self._H)
                        except Exception:
                            pass

                    detections.append({
                        'center':     (float(cx), float(cy)),
                        'width':      float(w),
                        'height':     float(h),
                        'angle':      angle_deg,
                        'confidence': float(confs[i]),
                        'class_id':   int(cls_ids[i]),
                        'points':     pts,
                        'w_mm':       w_mm,
                        'h_mm':       h_mm,
                        'angle_mm':   angle_mm,
                        'center_mm':  (cx_mm, cy_mm) if cx_mm is not None else None,
                    })

            annotated  = self._draw(self.image.copy(), detections)
            elapsed_ms = (datetime.now() - t0).total_seconds() * 1000

            self.finished.emit({
                'detections':      detections,
                'annotated_img':   annotated,
                'timestamp':       datetime.now(),
                'process_time_ms': elapsed_ms,
            })
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.finished.emit({'error': str(e)})

    @staticmethod
    def _draw(img, detections):
        for i, det in enumerate(detections):
            pts = det['points'].astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], True, (0, 255, 0), 2)

            cx, cy    = int(det['center'][0]), int(det['center'][1])
            angle_rad = math.radians(det['angle'])
            cv2.circle(img, (cx, cy), 5, (0, 0, 255), -1)
            cv2.arrowedLine(img, (cx, cy),
                            (cx + int(50 * math.cos(angle_rad)),
                             cy + int(50 * math.sin(angle_rad))),
                            (255, 80, 0), 2)

            if det['w_mm'] is not None:
                label = (f"#{i+1}  {det['w_mm']:.2f}x{det['h_mm']:.2f}mm"
                         f"  {det['angle_mm']:.2f}deg"
                         f"  [{det['confidence']:.2f}]")
            else:
                label = (f"#{i+1}  {det['width']:.2f}x{det['height']:.2f}px"
                         f"  {det['angle']:.2f}deg"
                         f"  [{det['confidence']:.2f}]")
            cv2.putText(img, label, (cx - 60, cy - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 255), 2)

        cv2.putText(img, f"Nails: {len(detections)}", (12, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 2)
        return img


# ───────────────────────────── STREAM THREAD ────────────────────────────────
class StreamThread(QThread):
    """Live streaming with per-frame YOLO inference."""
    raw_ready   = pyqtSignal(object)   # emits raw camera frame (BGR)
    frame_ready = pyqtSignal(object)   # emits annotated AI frame (BGR)
    status      = pyqtSignal(str)
    ai_time     = pyqtSignal(float)    # emits inference time in ms
    fps         = pyqtSignal(float)    # emits frames per second

    def __init__(self, model,
                 camera_index=0, roi_scale=1.0,
                 frame_width=2448, frame_height=2048,
                 exposure_us=10000.0, gain_db=1.0,
                 K=None, dist=None, H=None,
                 imgsz=640):
        super().__init__()
        self._model     = model
        self._cam_idx   = camera_index
        self._roi_scale = roi_scale
        self._fw        = frame_width
        self._fh        = frame_height
        self._exp_us    = exposure_us
        self._gain_db   = gain_db
        self._K         = K
        self._dist      = dist
        self._H         = H
        self._imgsz     = imgsz
        self._stop_flag = False
        self._roi       = None

    def run(self):
        cam = hik_cam.HikCamera(
            index=self._cam_idx,
            frame_width=self._fw, frame_height=self._fh,
            exposure_us=self._exp_us, gain_db=self._gain_db,
        )
        try:
            cam.open().start()

            # wait up to 5 s for first frame
            for _ in range(50):
                if cam.read() is not None:
                    break
                time.sleep(0.1)
            else:
                self.status.emit("No frames received from camera")
                return

            # centre-crop ROI
            first = cam.read()
            if self._roi_scale and 0 < self._roi_scale < 1:
                fh, fw = first.shape[:2]
                rw = int(fw * self._roi_scale)
                rh = int(fh * self._roi_scale)
                self._roi = ((fw - rw) // 2, (fh - rh) // 2, rw, rh)

            self.status.emit("Streaming")

            _fps_t   = time.perf_counter()
            _fps_cnt = 0

            while not self._stop_flag:
                bgr = cam.read()
                if bgr is None:
                    time.sleep(0.005)
                    continue

                # Emit raw BGR frame for the raw viewer
                self.raw_ready.emit(bgr)

                # BGR → RGB for YOLO inference
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                if self._roi is not None:
                    rx, ry, rw, rh = self._roi
                    crop = rgb[ry:ry + rh, rx:rx + rw]
                else:
                    crop = rgb

                t0 = time.perf_counter()
                annotated_rgb = self._infer_and_draw(crop)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                self.ai_time.emit(elapsed_ms)

                # FPS — update every 0.5 s
                _fps_cnt += 1
                _fps_elapsed = time.perf_counter() - _fps_t
                if _fps_elapsed >= 0.5:
                    current_fps = _fps_cnt / _fps_elapsed
                    self.fps.emit(current_fps)
                    _fps_cnt = 0
                    _fps_t   = time.perf_counter()

                cv2.putText(annotated_rgb, f"AI: {elapsed_ms:.1f} ms",
                            (12, 70), cv2.FONT_HERSHEY_SIMPLEX,
                            3.0, (255, 200, 0), 2)

                if self._roi is not None:
                    display_rgb = rgb.copy()
                    display_rgb[ry:ry + rh, rx:rx + rw] = annotated_rgb
                    cv2.rectangle(display_rgb, (rx, ry), (rx + rw, ry + rh),
                                  (0, 255, 255), 3)
                else:
                    display_rgb = annotated_rgb

                # RGB → BGR so update_image (which expects BGR) works correctly
                self.frame_ready.emit(cv2.cvtColor(display_rgb, cv2.COLOR_RGB2BGR))

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status.emit(f"Error: {e}")
        finally:
            cam.stop()
            self.status.emit("Stream stopped")

    def _infer_and_draw(self, crop):
        results   = self._model(crop, verbose=False, imgsz=self._imgsz)
        annotated = crop.copy()
        count     = 0

        if results[0].obb is not None:
            obb   = results[0].obb
            xywhr = obb.xywhr.cpu().numpy()
            boxes = obb.xyxyxyxy.cpu().numpy()
            confs = obb.conf.cpu().numpy()
            count = len(xywhr)

            for i in range(count):
                cx, cy, w, h, angle_rad = xywhr[i]
                angle_deg = math.degrees(float(angle_rad))
                pts_f = boxes[i].reshape(-1, 2).astype(np.float32)

                cv2.polylines(annotated,
                              [pts_f.astype(np.int32).reshape(-1, 1, 2)],
                              True, (0, 255, 0), 2)
                cv2.circle(annotated, (int(cx), int(cy)), 5, (0, 0, 255), -1)

                if self._K is not None and self._H is not None:
                    try:
                        w_mm, h_mm, ang_mm, _ = _px_to_mm(
                            pts_f, self._K, self._dist, self._H)
                        label = (f"#{i+1} {w_mm:.1f}x{h_mm:.1f}mm"
                                 f" {ang_mm:.1f}deg [{confs[i]:.2f}]")
                    except Exception:
                        label = (f"#{i+1} {w:.0f}x{h:.0f}px"
                                 f" {angle_deg:.1f}deg [{confs[i]:.2f}]")
                else:
                    label = (f"#{i+1} {w:.0f}x{h:.0f}px"
                             f" {angle_deg:.1f}deg [{confs[i]:.2f}]")

                cv2.putText(annotated, label,
                            (int(cx) - 50, int(cy) - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 3,
                            (0, 255, 255), 2)

        cv2.putText(annotated, f"Nails: {count}", (12, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 2)
        return annotated

    def stop(self):
        self._stop_flag = True


# ───────────────────────────── RESOURCE MONITOR ─────────────────────────────
class ResourceMonitorThread(threading.Thread):
    """Print CPU/RAM/GPU/VRAM to terminal at a fixed interval (non-Qt thread)."""

    def __init__(self, interval=1.0):
        super().__init__(daemon=True)
        self._stop = threading.Event()
        self._ivl  = interval
        self._nvml = None
        self._gh   = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._gh   = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            pass

    def _gpu_line(self):
        if self._nvml and self._gh:
            try:
                u  = self._nvml.nvmlDeviceGetUtilizationRates(self._gh)
                m  = self._nvml.nvmlDeviceGetMemoryInfo(self._gh)
                vu = m.used  / 1024**3
                vt = m.total / 1024**3
                return (f"GPU {u.gpu:3d}%  "
                        f"VRAM {vu:.1f}/{vt:.1f} GB "
                        f"({100*m.used/m.total:.0f}%)")
            except Exception:
                pass
        try:
            r = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=utilization.gpu,memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2)
            if r.returncode == 0:
                parts = r.stdout.strip().split(", ")
                gu = int(parts[0])
                vu = int(parts[1]) / 1024
                vt = int(parts[2]) / 1024
                return f"GPU {gu:3d}%  VRAM {vu:.1f}/{vt:.1f} GB"
        except Exception:
            pass
        return "GPU N/A"

    def run(self):
        print("\n" + "─" * 74)
        print("  Resource Monitor  (updates every 1 s while stream is active)")
        print("─" * 74)
        psutil.cpu_percent()  # prime
        while not self._stop.wait(self._ivl):
            cpu = psutil.cpu_percent()
            vm  = psutil.virtual_memory()
            ru  = vm.used  / 1024**3
            rt  = vm.total / 1024**3
            line = (f"\r  CPU {cpu:5.1f}%  "
                    f"RAM {ru:.1f}/{rt:.1f} GB ({vm.percent:.0f}%)  "
                    f"{self._gpu_line()}          ")
            print(line, end="", flush=True)
        print("\n" + "─" * 74)
        print("  Resource Monitor stopped.\n")

    def stop(self):
        self._stop.set()


# ───────────────────────── AI BOX RECEIVER THREAD ───────────────────────────
class ReceiverThread(QThread):
    """HTTP server that receives annotated image + JSON from the AI box."""
    result_received = pyqtSignal(dict, bytes)   # (json_data, png_bytes)

    def __init__(self, port=5050):
        super().__init__()
        self._port   = port
        self._server = None

    def run(self):
        emitter = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                try:
                    length    = int(self.headers.get("Content-Length", 0))
                    body      = self.rfile.read(length)
                    data      = json.loads(body)
                    img_bytes = base64.b64decode(data.pop("image_b64", ""))
                    emitter.result_received.emit(data, img_bytes)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')
                except Exception as e:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(str(e).encode())

            def log_message(self, *args):
                pass   # suppress HTTP access logs

        self._server = HTTPServer(("0.0.0.0", self._port), _Handler)
        self._server.serve_forever()

    def stop(self):
        if self._server:
            self._server.shutdown()
