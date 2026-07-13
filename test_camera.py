import os
import tkinter as tk
from tkinter import messagebox
import datetime
import faulthandler
import sys

import cv2
from PIL import Image, ImageTk

from hik_cam import HikCamera, MVS_AVAILABLE, MVS_IMPORT_ERROR

faulthandler.enable()


CAMERA_INDEX = 0
FRAME_WIDTH = 2448
FRAME_HEIGHT = 2048
EXPOSURE_TIME_US = 10000.0
GAIN_DB = 1.0
FPS_TARGET = 20
TRIGGER_MODE = False
DISPLAY_WIDTH = 780
DISPLAY_HEIGHT = 500

class HikCameraApp:
    def __init__(self, window, window_title):
        print("[test_camera] creating UI", flush=True)
        self.window = window
        self.window.title(window_title)
        self.window.geometry("800x650")
        
        # Khởi tạo các biến điều khiển Camera
        self.cam = None
        self.is_streaming = False
        self.current_frame = None

        # --- GIAO DIỆN (UI) ---
        # Khung hiển thị Video
        self.canvas = tk.Canvas(
            window, width=DISPLAY_WIDTH, height=DISPLAY_HEIGHT, bg="black")
        self.canvas.pack(padx=10, pady=10)

        # Khung chứa các nút bấm
        self.btn_frame = tk.Frame(window)
        self.btn_frame.pack(fill=tk.X, padx=10, pady=5)

        self.btn_capture = tk.Button(
            self.btn_frame,
            text="CAPTURE",
            command=self.capture_image,
            bg="#2ecc71",
            fg="white",
            height=2,
            width=15,
        )
        self.btn_capture.pack(side=tk.LEFT, padx=10)

        self.status_label = tk.Label(
            window,
            text="Status: initializing...",
            fg="blue",
        )
        self.status_label.pack(anchor=tk.W, padx=10, pady=5)

        # Tự động kết nối và chạy camera khi mở app
        self.init_camera()
        
        # Xử lý sự kiện khi đóng cửa sổ ứng dụng
        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)

    def init_camera(self):
        print("[test_camera] init_camera()", flush=True)
        print(
            f"[test_camera] MVS_AVAILABLE={MVS_AVAILABLE}, "
            f"MVS_IMPORT_ERROR={MVS_IMPORT_ERROR}",
            flush=True,
        )
        print(
            "[test_camera] LD_LIBRARY_PATH="
            f"{os.environ.get('LD_LIBRARY_PATH', '')}",
            flush=True,
        )

        if not MVS_AVAILABLE:
            self.status_label.config(
                text=f"Error: cannot load MVS SDK: {MVS_IMPORT_ERROR}",
                fg="red",
            )
            return

        try:
            print("[test_camera] creating HikCamera", flush=True)
            self.cam = HikCamera(
                index=CAMERA_INDEX,
                frame_width=FRAME_WIDTH,
                frame_height=FRAME_HEIGHT,
                exposure_us=EXPOSURE_TIME_US,
                gain_db=GAIN_DB,
                fps_target=FPS_TARGET,
                trigger_mode=TRIGGER_MODE,
            )
            print("[test_camera] opening camera", flush=True)
            self.cam.open()
            print("[test_camera] starting grabbing", flush=True)
            self.cam.start()
            print("[test_camera] camera started", flush=True)
            self.is_streaming = True
            self.status_label.config(
                text=f"Camera running ({FPS_TARGET} FPS)",
                fg="green",
            )
            self.update_frame()
        except Exception as exc:
            print(f"[test_camera] camera error: {exc}", file=sys.stderr, flush=True)
            if self.cam is not None:
                try:
                    self.cam.stop()
                except Exception as stop_exc:
                    print(
                        f"[test_camera] camera stop error: {stop_exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                self.cam = None
            self.is_streaming = False
            self.status_label.config(
                text=f"Camera connection error: {exc}",
                fg="red",
            )

    def update_frame(self):
        if self.is_streaming:
            frame = self.cam.read() if self.cam else None

            if frame is not None:
                self.current_frame = frame
                rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_img_resized = cv2.resize(
                    rgb_img, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

                # Hiển thị lên Tkinter Canvas
                img_pil = Image.fromarray(rgb_img_resized)
                img_tk = ImageTk.PhotoImage(image=img_pil)
                self.canvas.img_tk = img_tk  # Giữ reference để tránh bị garbage collection
                self.canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
                
        # Gọi lại hàm sau 30ms để tạo luồng video liên tục (~30-33 FPS trên GUI)
        self.window.after(30, self.update_frame)

    def capture_image(self):
        if hasattr(self, 'current_frame') and self.current_frame is not None:
            # Tạo thư mục 'captured_images' nếu chưa có
            if not os.path.exists("captured_images"):
                os.makedirs("captured_images")
                
            # Đặt tên file theo thời gian thực để không bị trùng
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"captured_images/IMG_{timestamp}.jpg"
            
            # Lưu ảnh bằng OpenCV
            cv2.imwrite(filename, self.current_frame)
            messagebox.showinfo("Saved", f"Image saved at:\n{filename}")
        else:
            messagebox.showwarning("Warning", "No camera frame received yet.")

    def on_closing(self):
        # Giải phóng tài nguyên camera an toàn trước khi tắt ứng dụng
        self.is_streaming = False
        if self.cam is not None:
            self.cam.stop()
        self.window.destroy()

# Khởi chạy ứng dụng
if __name__ == "__main__":
    print("[test_camera] starting Tk app", flush=True)
    root = tk.Tk()
    app = HikCameraApp(root, "Industrial Camera Control Module - Hikrobot USB3")
    root.mainloop()
