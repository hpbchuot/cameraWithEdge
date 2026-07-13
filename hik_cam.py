#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hik_cam.py — Camera connection module for Hikrobot/Hikvision USB3 cameras.

Public API:
    capture_once(save_image=False)
        Single-shot capture: open → grab one frame → close. Returns
        (image_bgr, saved_path|None).

    HikCamera(index, frame_width, frame_height, exposure_us, gain_db,
              fps_target, trigger_mode)
        Background-streaming wrapper. Use as:
            cam = HikCamera(0).open().start()
            frame = cam.read()        # repeat
            cam.stop()

This module has NO PyQt or YOLO dependency — pure camera I/O.
"""

import os
import sys
import threading
import time
from ctypes import (POINTER, byref, c_ubyte, cast, memset, sizeof)
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ─────────────────────────── MVS SDK SAFE IMPORT ────────────────────────────
MVS_PYTHON_PATH  = "/opt/MVS/Samples/64/Python/MvImport"
MVS_AVAILABLE    = False
MVS_IMPORT_ERROR = None

try:
    if Path(MVS_PYTHON_PATH).exists():
        sys.path.append(MVS_PYTHON_PATH)
        from MvCameraControl_class import *  # noqa: F401,F403
        MVS_AVAILABLE = True
    else:
        MVS_IMPORT_ERROR = f"MVS Python path not found: {MVS_PYTHON_PATH}"
except Exception as e:
    MVS_IMPORT_ERROR = str(e)


# ─────────────────────────── CONFIG ─────────────────────────────────────────
CAPTURE_DIR             = "captures"

# Single-shot capture defaults
HIK_FIX_SWAP_RB         = False       # Swap R/B if camera channel order wrong
HIK_GRAB_TIMEOUT_MS     = 3000
HIK_EXPOSURE_TIME_US    = 10000.0
HIK_GAIN                = 1.0

# Streaming pixel-format codes (raw MVS values)
_BAYER = {
    0x01080008: cv2.COLOR_BayerGR2BGR,
    0x01080009: cv2.COLOR_BayerRG2BGR,
    0x0108000A: cv2.COLOR_BayerGB2BGR,
    0x0108000B: cv2.COLOR_BayerBG2BGR,
}
_MONO8 = 0x01080001
_RGB8  = 0x02180014
_BGR8  = 0x02180015


# ─────────────────────────── HELPERS ────────────────────────────────────────
def check_ret(ret, message):
    """Raise if MVS SDK return code is non-zero."""
    if ret != 0:
        raise RuntimeError(f"{message} failed, ret = 0x{ret:08x}")


def safe_set_enum_by_string(cam, key, value):
    """Set enum node by string — warn (not crash) if camera lacks the node."""
    try:
        ret = cam.MV_CC_SetEnumValueByString(key, value)
        if ret == 0:
            print(f"  Set {key} = {value}")
        else:
            print(f"  Warning: cannot set {key} = {value}, ret = 0x{ret:08x}")
    except Exception as e:
        print(f"  Warning: cannot set {key} = {value}: {e}")


def safe_set_float(cam, key, value):
    """Set float node — warn (not crash) on failure."""
    try:
        ret = cam.MV_CC_SetFloatValue(key, float(value))
        if ret == 0:
            print(f"  Set {key} = {value}")
        else:
            print(f"  Warning: cannot set {key} = {value}, ret = 0x{ret:08x}")
    except Exception as e:
        print(f"  Warning: cannot set {key} = {value}: {e}")


def _set_int(cam, key, val):
    r = cam.MV_CC_SetIntValue(key, int(val))
    if r != 0:
        print(f"  Warning: SetIntValue({key}={val}) 0x{r:08X}")


def frame_to_numpy(frame_out):
    """Convert MVS SDK MV_FRAME_OUT struct into an OpenCV numpy array."""
    info       = frame_out.stFrameInfo
    width      = info.nWidth
    height     = info.nHeight
    frame_len  = info.nFrameLen
    pixel_type = info.enPixelType

    print(f"  Width={width}, Height={height}, FrameLen={frame_len}, "
          f"PixelType=0x{pixel_type:08X}")

    buffer = cast(frame_out.pBufAddr,
                  POINTER(c_ubyte * frame_len)).contents
    data = np.frombuffer(buffer, dtype=np.uint8).copy()

    if pixel_type == PixelType_Gvsp_Mono8:
        return data.reshape(height, width)
    if pixel_type == PixelType_Gvsp_RGB8_Packed:
        return cv2.cvtColor(data.reshape(height, width, 3), cv2.COLOR_RGB2BGR)
    if pixel_type == PixelType_Gvsp_BGR8_Packed:
        return data.reshape(height, width, 3)

    bayer_map = {
        PixelType_Gvsp_BayerRG8: cv2.COLOR_BAYER_RG2BGR,
        PixelType_Gvsp_BayerGR8: cv2.COLOR_BAYER_GR2BGR,
        PixelType_Gvsp_BayerGB8: cv2.COLOR_BAYER_GB2BGR,
        PixelType_Gvsp_BayerBG8: cv2.COLOR_BAYER_BG2BGR,
    }
    if pixel_type in bayer_map:
        return cv2.cvtColor(data.reshape(height, width), bayer_map[pixel_type])

    raise RuntimeError(f"Unsupported pixel format: 0x{pixel_type:08X}")


# ─────────────────────────── SINGLE-SHOT CAPTURE ────────────────────────────
def capture_once(save_image=False,
                 exposure_us=HIK_EXPOSURE_TIME_US,
                 gain_db=HIK_GAIN,
                 fix_swap_rb=HIK_FIX_SWAP_RB):
    """
    Open camera → grab one frame → close. Returns (image_bgr, saved_path|None).
    """
    if not MVS_AVAILABLE:
        raise RuntimeError(f"MVS SDK not loaded. Detail: {MVS_IMPORT_ERROR}")

    device_list = MV_CC_DEVICE_INFO_LIST()
    check_ret(MvCamera.MV_CC_EnumDevices(MV_USB_DEVICE, device_list),
              "Enum USB devices")
    print(f"USB camera count: {device_list.nDeviceNum}")
    if device_list.nDeviceNum == 0:
        raise RuntimeError("No Hikrobot/Hikvision USB3 camera found.")

    device_info = cast(device_list.pDeviceInfo[0],
                       POINTER(MV_CC_DEVICE_INFO)).contents
    cam = MvCamera()
    handle_created = is_open = is_grabbing = False

    try:
        check_ret(cam.MV_CC_CreateHandle(device_info), "Create handle")
        handle_created = True
        check_ret(cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0), "Open device")
        is_open = True
        print("Camera opened successfully.")

        safe_set_enum_by_string(cam, "TriggerMode",     "Off")
        safe_set_enum_by_string(cam, "AcquisitionMode", "Continuous")
        safe_set_enum_by_string(cam, "ExposureAuto",    "Off")
        safe_set_float(cam,          "ExposureTime",    exposure_us)
        safe_set_enum_by_string(cam, "GainAuto",        "Off")
        safe_set_float(cam,          "Gain",            gain_db)

        try:
            cam.MV_CC_SetImageNodeNum(1)
        except Exception:
            pass

        check_ret(cam.MV_CC_StartGrabbing(), "Start grabbing")
        is_grabbing = True

        frame_out = MV_FRAME_OUT()
        memset(byref(frame_out), 0, sizeof(frame_out))
        check_ret(cam.MV_CC_GetImageBuffer(frame_out, HIK_GRAB_TIMEOUT_MS),
                  "Get image buffer")

        try:
            image = frame_to_numpy(frame_out)
        finally:
            cam.MV_CC_FreeImageBuffer(frame_out)

        if fix_swap_rb and image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        saved_path = None
        if save_image:
            os.makedirs(CAPTURE_DIR, exist_ok=True)
            fname = datetime.now().strftime("hik_%Y%m%d_%H%M%S_%f.png")
            saved_path = os.path.join(CAPTURE_DIR, fname)
            cv2.imwrite(saved_path, image)
            print(f"Saved image: {saved_path}")

        return image, saved_path

    finally:
        if is_grabbing:
            cam.MV_CC_StopGrabbing()
        if is_open:
            cam.MV_CC_CloseDevice()
        if handle_created:
            cam.MV_CC_DestroyHandle()
        print("Camera closed.")


# ─────────────────────────── STREAMING CAMERA ───────────────────────────────
class HikCamera:
    """
    Background-grabbing wrapper around MvCamera.
    Use:   cam = HikCamera(0).open().start();  frame = cam.read();  cam.stop()
    """

    def __init__(self, index=0,
                 frame_width=2448, frame_height=2048,
                 exposure_us=10000.0, gain_db=1.0,
                 fps_target=0, trigger_mode=False):
        if not MVS_AVAILABLE:
            raise RuntimeError(f"MVS SDK not loaded. Detail: {MVS_IMPORT_ERROR}")
        self._cam      = MvCamera()
        self._index    = index
        self._fw       = frame_width
        self._fh       = frame_height
        self._exp_us   = exposure_us
        self._gain_db  = gain_db
        self._fps      = fps_target
        self._trig     = trigger_mode
        self._lock     = threading.Lock()
        self._frame    = None
        self._running  = False
        self._thread   = None
        self._buf      = None
        self._buf_size = 0

    # ── lifecycle ──────────────────────────────────────────────────────────
    def open(self):
        MvCamera.MV_CC_Initialize()
        dev_list = MV_CC_DEVICE_INFO_LIST()
        check_ret(MvCamera.MV_CC_EnumDevices(
            MV_GIGE_DEVICE | MV_USB_DEVICE, dev_list), "EnumDevices")

        if dev_list.nDeviceNum == 0:
            raise RuntimeError("No HikRobot cameras found.")
        if self._index >= dev_list.nDeviceNum:
            raise RuntimeError(
                f"Camera index {self._index} out of range "
                f"({dev_list.nDeviceNum} found).")

        print(f"Found {dev_list.nDeviceNum} camera(s), "
              f"opening index {self._index}")
        stDevInfo = cast(dev_list.pDeviceInfo[self._index],
                         POINTER(MV_CC_DEVICE_INFO)).contents
        check_ret(self._cam.MV_CC_CreateHandle(stDevInfo), "CreateHandle")

        ret = self._cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        if ret == 0x80000203:  # MV_E_ACCESS_DENIED
            print("  Camera held by another app — taking control")
            check_ret(self._cam.MV_CC_OpenDevice(
                MV_ACCESS_ExclusiveWithSwitch, 0), "OpenDevice(forced)")
        else:
            check_ret(ret, "OpenDevice")

        # GigE: negotiate optimal packet size
        if stDevInfo.nTLayerType == MV_GIGE_DEVICE:
            pkt = self._cam.MV_CC_GetOptimalPacketSize()
            if int(pkt) > 0:
                _set_int(self._cam, "GevSCPSPacketSize", pkt)

        self._apply_params()
        return self

    def start(self):
        stParam = MVCC_INTVALUE()
        check_ret(self._cam.MV_CC_GetIntValue("PayloadSize", stParam),
                  "PayloadSize")
        self._buf_size = stParam.nCurValue
        self._buf = (c_ubyte * self._buf_size)()
        check_ret(self._cam.MV_CC_StartGrabbing(), "StartGrabbing")
        self._running = True
        self._thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._thread.start()
        print("Grabbing started")
        return self

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        for fn in (self._cam.MV_CC_StopGrabbing,
                   self._cam.MV_CC_CloseDevice,
                   self._cam.MV_CC_DestroyHandle):
            try:
                fn()
            except Exception:
                pass
        try:
            MvCamera.MV_CC_Finalize()
        except Exception:
            pass

    # ── settings ───────────────────────────────────────────────────────────
    def _apply_params(self):
        cam = self._cam
        if self._fw > 0: _set_int(cam, "Width",  self._fw)
        if self._fh > 0: _set_int(cam, "Height", self._fh)
        safe_set_float(cam, "ExposureTime", self._exp_us)
        safe_set_float(cam, "Gain",         self._gain_db)
        if self._fps > 0:
            safe_set_float(cam, "AcquisitionFrameRate", float(self._fps))
            cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
        else:
            cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", False)
        cam.MV_CC_SetEnumValue("TriggerMode", 1 if self._trig else 0)
        print(f"Camera: {self._fw}x{self._fh}  exp={self._exp_us}us  "
              f"gain={self._gain_db}dB  "
              f"fps={'trigger' if self._trig else self._fps}")

    # ── background grab ────────────────────────────────────────────────────
    def _grab_loop(self):
        frame_info = MV_FRAME_OUT_INFO_EX()
        while self._running:
            ret = self._cam.MV_CC_GetOneFrameTimeout(
                self._buf, self._buf_size, frame_info, 1000)
            if ret != 0:
                continue
            bgr = self._raw_to_bgr(frame_info)
            if bgr is not None:
                with self._lock:
                    self._frame = bgr

    def _raw_to_bgr(self, info):
        nH, nW = info.nHeight, info.nWidth
        pt = info.enPixelType
        ch = 3 if pt in (_RGB8, _BGR8) else 1
        raw = np.frombuffer(self._buf, dtype=np.uint8, count=nH * nW * ch)
        if pt in _BAYER:
            return cv2.cvtColor(raw.reshape(nH, nW), _BAYER[pt])
        if pt == _MONO8:
            return cv2.cvtColor(raw.reshape(nH, nW), cv2.COLOR_GRAY2BGR)
        if pt == _RGB8:
            return cv2.cvtColor(raw.reshape(nH, nW, 3), cv2.COLOR_RGB2BGR)
        if pt == _BGR8:
            return raw.reshape(nH, nW, 3).copy()
        return None

    # ── read / trigger ─────────────────────────────────────────────────────
    def read(self):
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def trigger(self):
        self._cam.MV_CC_SetCommandValue("TriggerSoftware")
