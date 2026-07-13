#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gui_main.py — PyQt5 GUI + application entry point.

Wires camera (hik_cam) and processing threads (vision_processor) to widgets.

Run:
    cd ~/linux_basler_project
    source .venv/bin/activate
    export LD_LIBRARY_PATH=/opt/MVS/lib/64:$LD_LIBRARY_PATH
    python gui_main.py
"""

import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QFileDialog, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QMainWindow, QPushButton, QTextEdit, QVBoxLayout, QWidget,
)
from ultralytics import YOLO

# ── calibration helpers (Calib.py stays as a separate file) ──────────────────
sys.path.insert(0, str(Path(__file__).parent))
from Calib import HOMOGRAPHY_FILE, load_calibration, load_homography  # noqa: E402

# ── worker threads from our refactored module ────────────────────────────────
from PyQt5.QtCore import QThread, pyqtSignal as _Signal

from vision_processor import (
    AIProcessor,
    CameraCaptureThread,
    ReceiverThread,
    ResourceMonitorThread,
    StreamThread,
)


class _ExportThread(QThread):
    done = _Signal(str)   # engine path, or "ERROR: ..."

    def __init__(self, model, imgsz):
        super().__init__()
        self._model = model
        self._imgsz = imgsz

    def run(self):
        try:
            engine_path = self._model.export(
                format='engine', task='obb', imgsz=self._imgsz,
                dynamic=False, verbose=False)
            self.done.emit(str(engine_path))
        except Exception as e:
            self.done.emit(f"ERROR: {e}")


# ═════════════════════════════ CONFIGURATION ════════════════════════════════
# Edit these values to match your camera / calibration setup.

# Camera
CAMERA_INDEX   = 0            # Device index (0 = first detected camera)
FRAME_WIDTH    = 2448         # Sensor width  in px  (0 = camera default)
FRAME_HEIGHT   = 2048         # Sensor height in px  (0 = camera default)
EXPOSURE_TIME  = 10000.0      # Microseconds (10 ms)
GAIN           = 1.0          # dB
FPS_TARGET     = 0            # 0 = unlimited
TRIGGER_MODE   = False        # False = free-run, True = software trigger

# Stream display
ROI_SCALE      = 1            # Centre-crop fraction (0.0–1.0); 1 = full frame
STREAM_IMGSZ   = 1024         # YOLO inference input size during streaming (px)

# Calibration files
CALIB_FILE     = "calibration.npz"   # None to skip undistortion

# Output
RESULT_DIR     = "results"

# AI Box receiver
RECEIVER_PORT  = 5050             # port the GUI listens on for AI box results
# ════════════════════════════════════════════════════════════════════════════


# ───────────────────────────── IMAGE VIEWER WIDGET ──────────────────────────
class ImageViewer(QLabel):
    """QLabel that displays an OpenCV BGR/gray numpy image, scaled to fit."""

    def __init__(self, title="Image"):
        super().__init__()
        self.setMinimumSize(500, 400)
        self.setFrameStyle(QFrame.Box)
        self.setAlignment(Qt.AlignCenter)
        self.setText(title)
        self.setStyleSheet(
            "background-color: #2b2b2b; color: white; font-size: 14px;")
        self._last = None

    def update_image(self, cv_image):
        self._last = cv_image
        if cv_image is None:
            self.setText("No Image")
            return
        if len(cv_image.shape) == 2:
            rgb = cv2.cvtColor(cv_image, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg   = QImage(rgb.tobytes(), w, h, ch * w, QImage.Format_RGB888)
        pix    = QPixmap.fromImage(qimg)
        scaled = pix.scaled(self.size(), Qt.KeepAspectRatio,
                            Qt.SmoothTransformation)
        self.setPixmap(scaled)

    def resizeEvent(self, event):
        if self._last is not None:
            self.update_image(self._last)
        super().resizeEvent(event)


# ───────────────────────────── MAIN WINDOW ──────────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self, model_path):
        super().__init__()
        self.model_path     = model_path
        self.model          = None
        self.current_image  = None
        self.last_stream    = None
        self.capture_thread = None
        self.ai_thread      = None
        self.stream_thread  = None
        self.res_monitor    = None
        self.auto_process   = True
        self._K = self._dist = self._H = None
        self._export_thread  = None
        self._receiver       = None

        # Track both paths so we can toggle
        if model_path.endswith('.engine'):
            self._engine_path = model_path
            pt = os.path.splitext(model_path)[0] + '.pt'
            self._pt_path = pt if os.path.exists(pt) else None
        else:
            self._pt_path = model_path
            eng = os.path.splitext(model_path)[0] + '.engine'
            self._engine_path = eng if os.path.exists(eng) else None

        self._init_ui()
        self._load_calibration()
        self._load_model()
        self._start_receiver()

    # ── UI layout ──────────────────────────────────────────────────────────
    def _init_ui(self):
        self.setWindowTitle("Vision Robot - Hikrobot Camera + YOLO")
        self.setGeometry(100, 100, 1500, 850)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        # LEFT — image viewers
        left = QWidget()
        ll = QVBoxLayout(left)

        raw_gb = QGroupBox("📷 Ảnh thô từ camera")
        rl = QVBoxLayout(raw_gb)
        self.raw_viewer = ImageViewer("Chờ chụp ảnh từ Hikrobot...")
        rl.addWidget(self.raw_viewer)
        ll.addWidget(raw_gb)

        proc_gb = QGroupBox("🤖 Ảnh đã xử lý AI")
        pl = QVBoxLayout(proc_gb)
        self.proc_viewer = ImageViewer("Chờ xử lý AI...")
        pl.addWidget(self.proc_viewer)
        ll.addWidget(proc_gb)
        ll.setStretchFactor(raw_gb, 1)
        ll.setStretchFactor(proc_gb, 1)

        # RIGHT — controls + info
        right = QWidget()
        rl2 = QVBoxLayout(right)
        rl2.setSpacing(15)

        # buttons
        btn_gb = QGroupBox("🎮 Điều khiển")
        bl = QVBoxLayout(btn_gb)

        self.stream_btn = self._make_button(
            "▶  Start Stream", 55,
            "background-color: #FF9800; color: white;",
            self.toggle_stream)
        self.capture_btn = self._make_button(
            "📸 CHỤP ẢNH + XỬ LÝ AI", 55,
            "background-color: #4CAF50;",
            self.on_capture_clicked)
        self.process_btn = self._make_button(
            "🧠 XỬ LÝ AI LẠI", 50,
            "background-color: #2196F3;",
            self.on_process_clicked)
        self.process_btn.setEnabled(False)
        self.save_btn = self._make_button(
            "💾 Save Frame", 45,
            "background-color: #9C27B0; color: white;",
            self.save_current_frame)
        self.load_img_btn = self._make_button(
            "📂 Tải ảnh từ file", 40, "", self.load_image_file)
        self.trt_btn = self._make_button(
            "⚡ Export TensorRT", 40,
            "background-color: #607D8B; color: white;",
            self.on_trt_btn_clicked)

        for b in (self.stream_btn, self.capture_btn, self.process_btn,
                  self.save_btn, self.load_img_btn, self.trt_btn):
            bl.addWidget(b)
        rl2.addWidget(btn_gb)

        # params panel
        params_gb = QGroupBox("⚙️ Parameters (edit top of gui_main.py)")
        pgl = QVBoxLayout(params_gb)
        self.params_text = QTextEdit()
        self.params_text.setReadOnly(True)
        self.params_text.setFont(QFont("Courier", 9))
        self.params_text.setMaximumHeight(220)
        pgl.addWidget(self.params_text)
        rl2.addWidget(params_gb)

        # results panel
        info_gb = QGroupBox("📊 Kết quả phát hiện")
        il = QVBoxLayout(info_gb)
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setFont(QFont("Courier", 10))
        il.addWidget(self.info_text)
        rl2.addWidget(info_gb)

        # stats
        stats_gb = QGroupBox("⚙️ Thống kê")
        sl = QGridLayout(stats_gb)
        self.stats = {
            'model':   QLabel(f"Model: {os.path.basename(self.model_path)}"),
            'fps':     QLabel("FPS: --"),
            'count':   QLabel("Số lượng móng: 0"),
            'capture': QLabel("Thời gian chụp: -- ms"),
            'time':    QLabel("Thời gian xử lý: -- ms"),
        }
        for i, lab in enumerate(self.stats.values()):
            sl.addWidget(lab, i, 0)
        rl2.addWidget(stats_gb)

        # AI box receiver status
        self.aibox_label = QLabel(f"📦 AI Box: chờ kết nối (port {RECEIVER_PORT})")
        self.aibox_label.setStyleSheet(
            "padding: 4px; background-color: #1a1a2e; color: #888;")
        rl2.addWidget(self.aibox_label)

        # status
        self.status_label = QLabel("⏳ Đang load model...")
        self.status_label.setStyleSheet(
            "padding: 5px; background-color: #333; color: #ff0;")
        rl2.addWidget(self.status_label)

        rl2.setStretchFactor(btn_gb, 1)
        rl2.setStretchFactor(info_gb, 3)
        rl2.setStretchFactor(stats_gb, 1)

        layout.addWidget(left, 3)
        layout.addWidget(right, 1)

        self._refresh_params()

    @staticmethod
    def _make_button(text, height, extra_style, slot):
        b = QPushButton(text)
        b.setFixedHeight(height)
        b.setStyleSheet(f"font-size: 14px; font-weight: bold; {extra_style}")
        b.clicked.connect(slot)
        return b

    # ── calibration + model ────────────────────────────────────────────────
    def _load_calibration(self):
        calib_ok = homo_ok = False
        if CALIB_FILE and Path(CALIB_FILE).exists():
            self._K, self._dist, _ = load_calibration(CALIB_FILE)
            calib_ok = True
        if Path(HOMOGRAPHY_FILE).exists():
            self._H = load_homography(HOMOGRAPHY_FILE)
            homo_ok = True
        self._refresh_params()
        if calib_ok and homo_ok:
            self.status_label.setText(
                "✅ Calibration + Homography loaded — mm mode active")
        elif calib_ok:
            self.status_label.setText(
                "⚠️ Calibration loaded, no homography — px mode")
        else:
            self.status_label.setText("⚠️ No calibration files — px mode")

    def _load_model(self):
        try:
            self.status_label.setText(f"⏳ Loading model: {self.model_path}...")
            task = 'obb'
            self.model = YOLO(self.model_path, task=task)
            # TensorRT engines don't need .to('cuda'); PyTorch models do
            if not self.model_path.endswith('.engine'):
                self.model.to('cuda')
            self.status_label.setText(
                f"✅ Model loaded! (device: {self.model.device})")
            self.stats['model'].setText(
                f"Model: {os.path.basename(self.model_path)}")
        except Exception as e:
            self.status_label.setText(f"❌ Lỗi load model: {e}")
            return
        if hasattr(self, 'trt_btn'):
            self._update_trt_btn()
        print(f"Device: {self.model.device}")
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'yaml'):
            print(f"Model scale: {self.model.model.yaml.get('scale', 'unknown')}")

    def _update_trt_btn(self):
        if self.model_path.endswith('.engine'):
            self.trt_btn.setText("🔄 Switch to PyTorch")
            self.trt_btn.setStyleSheet(
                "font-size: 14px; font-weight: bold; "
                "background-color: #F44336; color: white;")
        elif self._engine_path:
            self.trt_btn.setText("⚡ Switch to TensorRT")
            self.trt_btn.setStyleSheet(
                "font-size: 14px; font-weight: bold; "
                "background-color: #4CAF50; color: white;")
        else:
            self.trt_btn.setText("⚡ Export TensorRT")
            self.trt_btn.setStyleSheet(
                "font-size: 14px; font-weight: bold; "
                "background-color: #607D8B; color: white;")

    def on_trt_btn_clicked(self):
        if self.model_path.endswith('.engine'):
            # Switch back to PyTorch
            if self._pt_path:
                self._switch_model(self._pt_path)
        elif self._engine_path:
            # Switch to existing engine
            self._switch_model(self._engine_path)
        else:
            # Export new engine
            self._do_export()

    def _switch_model(self, new_path):
        was_streaming = bool(self.stream_thread and self.stream_thread.isRunning())
        if was_streaming:
            self._stop_stream()
        self.model_path = new_path
        self._load_model()
        self._refresh_params()
        if was_streaming:
            self._start_stream()

    def _do_export(self):
        if self.model is None:
            self.status_label.setText("❌ Model chưa được load!")
            return
        self.trt_btn.setEnabled(False)
        self.status_label.setText("⏳ Đang export TensorRT FP32 (vài phút)...")

        self._export_thread = _ExportThread(self.model, STREAM_IMGSZ)
        self._export_thread.done.connect(self._on_export_done)
        self._export_thread.start()

    def _on_export_done(self, result):
        self.trt_btn.setEnabled(True)
        if result.startswith("ERROR:"):
            self.status_label.setText(f"❌ Export thất bại: {result[7:]}")
            return
        self._engine_path = result
        self.status_label.setText(
            f"✅ TensorRT engine ready: {os.path.basename(result)}")
        self._update_trt_btn()
        
    def _refresh_params(self):
        calib_ok = "✅ loaded" if self._K is not None else "❌ missing"
        homo_ok  = "✅ loaded" if self._H is not None else "❌ missing"
        mode     = "mm" if self._H is not None else "px"
        text = "\n".join([
            "─── Model ────────────────────",
            f"  File         : {os.path.basename(self.model_path)}",
            "─── Calibration ──────────────",
            f"  calibration  : {calib_ok}",
            f"  homography   : {homo_ok}",
            f"  Output unit  : {mode}",
            "─── Camera ───────────────────",
            f"  Index        : {CAMERA_INDEX}",
            f"  Resolution   : {FRAME_WIDTH} x {FRAME_HEIGHT} px",
            f"  Exposure     : {EXPOSURE_TIME} µs",
            f"  Gain         : {GAIN} dB",
            f"  FPS target   : {FPS_TARGET}",
            "─── Stream ───────────────────",
            f"  ROI scale    : {ROI_SCALE}",
            f"  Infer imgsz  : {STREAM_IMGSZ} px",
        ])
        self.params_text.setText(text)

    # ── load from disk ─────────────────────────────────────────────────────
    def load_image_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Chọn ảnh", "",
            "Image Files (*.png *.jpg *.jpeg *.bmp)")
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            self.status_label.setText("❌ Không đọc được ảnh")
            return
        self.current_image = img
        self.raw_viewer.update_image(img)
        self.process_btn.setEnabled(True)
        self.status_label.setText(f"✅ Đã tải ảnh: {os.path.basename(path)}")

    # ── capture button ─────────────────────────────────────────────────────
    def on_capture_clicked(self):
        if self.capture_thread and self.capture_thread.isRunning():
            return
        self.status_label.setText("📸 Đang chụp ảnh từ camera Hikrobot...")
        self.capture_btn.setEnabled(False)
        self.process_btn.setEnabled(False)
        self.info_text.setText("Đang chụp ảnh từ camera...\n")

        self.capture_thread = CameraCaptureThread(save_image=False)
        self.capture_thread.finished.connect(self._on_capture_finished)
        self.capture_thread.start()

    def _on_capture_finished(self, result):
        self.capture_btn.setEnabled(True)
        if 'error' in result:
            self.status_label.setText(f"❌ Lỗi chụp ảnh: {result['error']}")
            self.info_text.setText(
                "LỖI CHỤP ẢNH CAMERA\n"
                "=====================\n"
                f"{result['error']}\n\n"
                "Gợi ý kiểm tra:\n"
                "- Camera đã được attach sang WSL chưa? Kiểm tra bằng lsusb.\n"
                "- MVS SDK đã cài đúng /opt/MVS chưa?\n"
                "- LD_LIBRARY_PATH đã có /opt/MVS/lib/64 chưa?\n"
                "- Có app khác đang giữ camera không?\n")
            return

        self.current_image = result['image']
        self.raw_viewer.update_image(self.current_image)
        self.process_btn.setEnabled(True)

        t_ms = result.get('capture_time_ms', 0)
        saved_path = result.get('saved_path')
        self.stats['capture'].setText(f"Thời gian chụp: {t_ms:.1f} ms")
        self.status_label.setText(
            f"✅ Đã chụp ảnh từ camera ({t_ms:.0f} ms), đang xử lý AI...")
        self.info_text.setText(
            "ĐÃ CHỤP ẢNH TỪ CAMERA\n"
            "======================\n"
            f"Thời gian chụp: {t_ms:.1f} ms\n"
            f"File lưu: {saved_path}\n\n"
            "Đang xử lý AI...\n")

        if self.auto_process:
            self.on_process_clicked()

    # ── process button ─────────────────────────────────────────────────────
    def on_process_clicked(self):
        if self.current_image is None:
            self.status_label.setText(
                "⚠️ Chưa có ảnh, hãy chụp hoặc tải ảnh trước!")
            return
        if self.model is None:
            self.status_label.setText("❌ Model chưa được load!")
            return
        self.status_label.setText("🔄 Đang xử lý AI...")
        self.process_btn.setEnabled(False)

        self.ai_thread = AIProcessor(
            self.model, self.current_image,
            K=self._K, dist=self._dist, H=self._H)
        self.ai_thread.finished.connect(self._on_ai_finished)
        self.ai_thread.start()

    def _on_ai_finished(self, result):
        self.process_btn.setEnabled(True)
        if 'error' in result:
            self.status_label.setText(f"❌ Lỗi: {result['error']}")
            return

        detections = result['detections']
        annotated  = result['annotated_img']
        t_ms       = result['process_time_ms']

        self.proc_viewer.update_image(annotated)

        os.makedirs(RESULT_DIR, exist_ok=True)
        fname = result['timestamp'].strftime("result_%Y%m%d_%H%M%S_%f.png")
        fpath = os.path.join(RESULT_DIR, fname)
        cv2.imwrite(fpath, annotated)
        print(f"Saved AI result: {fpath}")

        self.stats['count'].setText(f"Số lượng móng: {len(detections)}")
        self.stats['time'].setText(f"Thời gian xử lý: {t_ms:.1f} ms")

        self.info_text.setText(self._format_results(
            detections, t_ms, result['timestamp'], fpath))
        self.status_label.setText(
            f"✅ Hoàn tất - Phát hiện {len(detections)} móng trong {t_ms:.0f}ms")

    @staticmethod
    def _format_results(detections, t_ms, timestamp, fpath):
        s  = f"=== KẾT QUẢ NHẬN DẠNG ({timestamp.strftime('%H:%M:%S')}) ===\n"
        s += f"Thời gian xử lý: {t_ms:.1f} ms\n"
        s += f"Tổng số móng: {len(detections)}\n"
        s += f"File kết quả AI: {fpath}\n"
        s += "=" * 50 + "\n\n"

        if not detections:
            s += ("⚠️ KHÔNG PHÁT HIỆN MÓNG NÀO!\n"
                  "Kiểm tra:\n"
                  "  - Model có đúng YOLO OBB không?\n"
                  "  - Ảnh test có chứa đối tượng model đã học không?\n"
                  "  - Thử dùng ảnh thật từ camera.\n")
            return s

        for idx, det in enumerate(detections):
            cx, cy = det['center']
            s += f"🔹 MÓNG #{idx + 1}:\n"
            if det['w_mm'] is not None:
                cxm, cym = det['center_mm']
                s += f"   📍 Tâm   : ({cxm:.1f}, {cym:.1f}) mm\n"
                s += f"   📏 Size  : {det['w_mm']:.2f} x {det['h_mm']:.2f} mm\n"
                s += f"   🔄 Angle : {det['angle_mm']:.2f}°\n"
            else:
                s += f"   📍 Tâm   : ({cx:.0f}, {cy:.0f}) px\n"
                s += f"   📏 Size  : {det['width']:.0f} x {det['height']:.0f} px\n"
                s += f"   🔄 Angle : {det['angle']:.2f}°\n"
            s += f"   🎯 Conf  : {det['confidence']:.2f}\n"
            s += "-" * 35 + "\n"

        centers = sorted([d['center'] for d in detections], key=lambda p: p[0])
        s += "\n=== 🦾 ĐƯỜNG ĐI TỐI ƯU CHO ROBOT ===\n"
        for i, c in enumerate(centers):
            s += f"Bước {i + 1}: → ({c[0]:.0f}, {c[1]:.0f})\n"
        return s

    # ── streaming ──────────────────────────────────────────────────────────
    def toggle_stream(self):
        if self.stream_thread and self.stream_thread.isRunning():
            self._stop_stream()
        else:
            self._start_stream()

    def _start_stream(self):
        if self.model is None:
            self.status_label.setText("❌ Model chưa được load!")
            return
        self.stream_thread = StreamThread(
            self.model,
            camera_index=CAMERA_INDEX,
            roi_scale=ROI_SCALE,
            frame_width=FRAME_WIDTH,
            frame_height=FRAME_HEIGHT,
            exposure_us=EXPOSURE_TIME,
            gain_db=GAIN,
            K=self._K, dist=self._dist, H=self._H,
            imgsz=STREAM_IMGSZ,
        )
        self.stream_thread.raw_ready.connect(self._on_raw_frame)
        self.stream_thread.frame_ready.connect(self._on_stream_frame)
        self.stream_thread.status.connect(self._on_stream_status)
        self.stream_thread.ai_time.connect(self._on_stream_ai_time)
        self.stream_thread.fps.connect(self._on_stream_fps)
        self.stream_thread.start()

        self.res_monitor = ResourceMonitorThread(interval=1.0)
        self.res_monitor.start()

        self.stream_btn.setText("⏹  Stop Stream")
        self.stream_btn.setStyleSheet(
            "font-size: 14px; font-weight: bold; "
            "background-color: #f44336; color: white;")

    def _stop_stream(self):
        if self.res_monitor:
            self.res_monitor.stop()
            self.res_monitor = None
        if self.stream_thread:
            self.stream_thread.stop()
            self.stream_thread.wait(3000)
            self.stream_thread = None
        self.stream_btn.setText("▶  Start Stream")
        self.stream_btn.setStyleSheet(
            "font-size: 14px; font-weight: bold; "
            "background-color: #FF9800; color: white;")
        self.stats['fps'].setText("FPS: --")

    def _on_raw_frame(self, frame):
        self.last_stream = frame
        self.raw_viewer.update_image(frame)

    def _on_stream_frame(self, frame):
        self.proc_viewer.update_image(frame)

    def _on_stream_status(self, msg):
        self.status_label.setText(f"📹 {msg}")

    def _on_stream_ai_time(self, ms):
        self.stats['time'].setText(f"Thời gian xử lý: {ms:.1f} ms")

    def _on_stream_fps(self, fps):
        self.stats['fps'].setText(f"FPS: {fps:.1f}")

    # ── AI box receiver ────────────────────────────────────────────────────
    def _start_receiver(self):
        self._receiver = ReceiverThread(port=RECEIVER_PORT)
        self._receiver.result_received.connect(self._on_ai_box_result)
        self._receiver.start()

    def _on_ai_box_result(self, data, img_bytes):
        import numpy as np

        # Decode image bytes → BGR numpy array
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            self.proc_viewer.update_image(img)

        # Update stats
        total = data.get("total_nails", 0)
        t_ms  = data.get("process_time_ms", 0)
        ts    = data.get("timestamp", "")
        self.stats['count'].setText(f"Số lượng móng: {total}")
        self.stats['time'].setText(f"Thời gian xử lý: {t_ms} ms")

        # Update AI box label
        self.aibox_label.setText(f"📦 AI Box: ✅ nhận lúc {ts}  |  {total} móng  |  {t_ms} ms")
        self.aibox_label.setStyleSheet(
            "padding: 4px; background-color: #1a2e1a; color: #4caf50;")

        # Update results panel
        self.info_text.setText(self._format_aibox_results(data))

    @staticmethod
    def _format_aibox_results(data):
        ts    = data.get("timestamp", "?")
        t_ms  = data.get("process_time_ms", 0)
        total = data.get("total_nails", 0)
        unit  = data.get("unit", "px")
        nails = data.get("nails", [])

        s  = f"=== KẾT QUẢ TỪ AI BOX ({ts}) ===\n"
        s += f"Thời gian xử lý: {t_ms} ms\n"
        s += f"Tổng số móng: {total}\n"
        s += "=" * 50 + "\n\n"

        for det in nails:
            idx  = det.get("id", "?")
            conf = det.get("confidence", 0)
            s += f"🔹 MÓNG #{idx}:\n"
            if unit == "mm" and det.get("center_mm"):
                cx, cy = det["center_mm"]
                w,  h  = det["size_mm"]
                ang    = det["angle_mm"]
                s += f"   📍 Tâm   : ({cx}, {cy}) mm\n"
                s += f"   📏 Size  : {w} x {h} mm\n"
                s += f"   🔄 Angle : {ang}°\n"
            else:
                cx, cy = det["center_px"]
                w,  h  = det["size_px"]
                ang    = det["angle_deg"]
                s += f"   📍 Tâm   : ({cx}, {cy}) px\n"
                s += f"   📏 Size  : {w} x {h} px\n"
                s += f"   🔄 Angle : {ang}°\n"
            s += f"   🎯 Conf  : {conf}\n"
            s += "-" * 35 + "\n"

        path = data.get("robot_path", [])
        if path:
            s += "\n=== 🦾 ĐƯỜNG ĐI TỐI ƯU CHO ROBOT ===\n"
            for i, (x, y) in enumerate(path):
                s += f"Bước {i + 1}: → ({x}, {y})\n"
        return s

    # ── save ───────────────────────────────────────────────────────────────
    def save_current_frame(self):
        frame = (self.last_stream
                 if self.last_stream is not None
                 else self.current_image)
        if frame is None:
            self.status_label.setText("⚠️ No frame to save")
            return
        os.makedirs(RESULT_DIR, exist_ok=True)
        fname = datetime.now().strftime("saved_%Y%m%d_%H%M%S_%f.png")
        path  = os.path.join(RESULT_DIR, fname)
        cv2.imwrite(path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        self.status_label.setText(f"💾 Saved: {path}")

    def closeEvent(self, event):
        self._stop_stream()
        if self._receiver:
            self._receiver.stop()
            self._receiver.wait(2000)
        if self._export_thread and self._export_thread.isRunning():
            self._export_thread.quit()
            self._export_thread.wait(3000)
        super().closeEvent(event)


# ───────────────────────────── ENTRY POINT ──────────────────────────────────
def _find_model_path(preferred="best.pt"):
    # Prefer TensorRT engine if available (same stem, .engine extension)
    engine = os.path.splitext(preferred)[0] + ".engine"
    if os.path.exists(engine):
        return engine
    if os.path.exists(preferred):
        return preferred
    # Fallback: any .engine first, then any .pt
    for ext in ('.engine', '.pt'):
        matches = [f for f in os.listdir('.') if f.endswith(ext)]
        if matches:
            return matches[0]
    return None


def main():
    app = QApplication(sys.argv)

    model_path = _find_model_path()
    if model_path is None:
        print("❌ Không tìm thấy file .pt nào trong thư mục hiện tại.")
        print(f"   Thư mục: {os.getcwd()}")
        sys.exit(1)
    print(f"Using model: {model_path}")

    win = MainWindow(model_path)
    win.show()
    sys.exit(app.exec_())



if __name__ == "__main__":
    main()
