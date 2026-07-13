#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Concurrent camera smoke test for a Qualcomm board.

Starts two live grab loops at the same time:
  - Basler camera through pypylon
  - Hikrobot camera through the MVS SDK

The test only logs that frames are being received from both cameras. It does
not display or save images.

Optional environment variables:
  TEST_DURATION_SEC    default: 10
  BASLER_INDEX         default: 0
  HIK_INDEX            default: 0
  HIK_FRAME_WIDTH      default: 0  (0 = camera default)
  HIK_FRAME_HEIGHT     default: 0  (0 = camera default)
  HIK_EXPOSURE_US      default: 10000
  HIK_GAIN_DB          default: 1.0
  HIK_FPS_TARGET       default: 0  (0 = unlimited/camera default)
"""

import os
import platform
import sys
import threading
import time
from ctypes import POINTER, c_ubyte, cast
from dataclasses import dataclass
from typing import Optional

try:
    from pypylon import pylon
    HAS_PYPYLON = True
except ImportError as exc:
    pylon = None
    HAS_PYPYLON = False
    PYPYLON_IMPORT_ERROR = str(exc)
else:
    PYPYLON_IMPORT_ERROR = None

MVS_IMPORT_ERROR = None
HAS_MVS = False
for path in (
    "/opt/MVS/Samples/64/Python/MvImport",
    "/opt/MVS/Samples/64/Python",
):
    if os.path.exists(path) and path not in sys.path:
        sys.path.append(path)

try:
    from MvCameraControl_class import *  # noqa: F401,F403
    HAS_MVS = True
except Exception as exc:
    MVS_IMPORT_ERROR = str(exc)


TEST_DURATION_SEC = float(os.getenv("TEST_DURATION_SEC", "10"))
BASLER_INDEX = int(os.getenv("BASLER_INDEX", "0"))
HIK_INDEX = int(os.getenv("HIK_INDEX", "0"))
HIK_FRAME_WIDTH = int(os.getenv("HIK_FRAME_WIDTH", "0"))
HIK_FRAME_HEIGHT = int(os.getenv("HIK_FRAME_HEIGHT", "0"))
HIK_EXPOSURE_US = float(os.getenv("HIK_EXPOSURE_US", "10000"))
HIK_GAIN_DB = float(os.getenv("HIK_GAIN_DB", "1.0"))
HIK_FPS_TARGET = float(os.getenv("HIK_FPS_TARGET", "0"))


def find_mvs_libraries():
    matches = []
    for root, _, files in os.walk("/opt/MVS"):
        if "libMvCameraControl.so" in files:
            matches.append(os.path.join(root, "libMvCameraControl.so"))
    return sorted(matches)


def mvs_diagnostic():
    machine = platform.machine()
    expected = {
        "aarch64": "/opt/MVS/lib/aarch64/libMvCameraControl.so",
        "x86_64": "/opt/MVS/lib/64/libMvCameraControl.so",
    }.get(machine, "/opt/MVS/lib/<arch>/libMvCameraControl.so")
    found = find_mvs_libraries()
    lines = [
        f"platform.machine() = {machine}",
        f"expected MVS lib   = {expected}",
        f"expected exists    = {os.path.exists(expected)}",
        f"MVS import error   = {MVS_IMPORT_ERROR}",
    ]
    if found:
        lines.append("found MVS libs:")
        lines.extend(f"  - {path}" for path in found)
    else:
        lines.append("found MVS libs    = none under /opt/MVS")
    return "\n".join(lines)


@dataclass
class StreamStatus:
    name: str
    frames: int = 0
    last_shape: str = "-"
    error: Optional[str] = None
    started: bool = False
    stopped: bool = False


class BaslerWorker(threading.Thread):
    def __init__(self, stop_event, status):
        super().__init__(daemon=True)
        self.stop_event = stop_event
        self.status = status

    def run(self):
        if not HAS_PYPYLON:
            self.status.error = f"pypylon import failed: {PYPYLON_IMPORT_ERROR}"
            return

        camera = None
        try:
            factory = pylon.TlFactory.GetInstance()
            devices = factory.EnumerateDevices()
            if not devices:
                raise RuntimeError("No Basler camera found")
            if BASLER_INDEX >= len(devices):
                raise RuntimeError(
                    f"Basler index {BASLER_INDEX} out of range "
                    f"({len(devices)} found)"
                )

            dev = devices[BASLER_INDEX]
            print(
                "[BASLER] opening "
                f"{dev.GetModelName()} SN={dev.GetSerialNumber()}",
                flush=True,
            )
            camera = pylon.InstantCamera(factory.CreateDevice(dev))
            camera.Open()
            camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
            self.status.started = True

            while not self.stop_event.is_set() and camera.IsGrabbing():
                result = camera.RetrieveResult(
                    1000, pylon.TimeoutHandling_Return)
                if result is None:
                    continue
                try:
                    if result.GrabSucceeded():
                        self.status.frames += 1
                        self.status.last_shape = (
                            f"{result.GetWidth()}x{result.GetHeight()}"
                        )
                    else:
                        self.status.error = (
                            f"grab failed: 0x{result.GetErrorCode():08x} "
                            f"{result.GetErrorDescription()}"
                        )
                finally:
                    result.Release()
        except Exception as exc:
            self.status.error = str(exc)
        finally:
            if camera is not None:
                try:
                    if camera.IsGrabbing():
                        camera.StopGrabbing()
                    if camera.IsOpen():
                        camera.Close()
                except Exception as exc:
                    self.status.error = self.status.error or str(exc)
            self.status.stopped = True


class HikrobotWorker(threading.Thread):
    def __init__(self, stop_event, status):
        super().__init__(daemon=True)
        self.stop_event = stop_event
        self.status = status

    def run(self):
        if not HAS_MVS:
            self.status.error = "MVS SDK import failed"
            print("[HIKROBOT] MVS diagnostic:\n" + mvs_diagnostic(),
                  flush=True)
            return

        cam = None
        handle_created = False
        opened = False
        grabbing = False
        try:
            print(f"[HIKROBOT] opening index {HIK_INDEX}", flush=True)

            try:
                MvCamera.MV_CC_Initialize()
            except Exception:
                pass

            device_list = MV_CC_DEVICE_INFO_LIST()
            ret = MvCamera.MV_CC_EnumDevices(
                MV_GIGE_DEVICE | MV_USB_DEVICE, device_list)
            if ret != 0:
                raise RuntimeError(f"EnumDevices failed, ret=0x{ret:08x}")
            if device_list.nDeviceNum == 0:
                raise RuntimeError("No Hikrobot camera found")
            if HIK_INDEX >= device_list.nDeviceNum:
                raise RuntimeError(
                    f"Hikrobot index {HIK_INDEX} out of range "
                    f"({device_list.nDeviceNum} found)"
                )

            dev_info = cast(
                device_list.pDeviceInfo[HIK_INDEX],
                POINTER(MV_CC_DEVICE_INFO),
            ).contents
            cam = MvCamera()

            ret = cam.MV_CC_CreateHandle(dev_info)
            if ret != 0:
                raise RuntimeError(f"CreateHandle failed, ret=0x{ret:08x}")
            handle_created = True

            ret = cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
            if ret == 0x80000203:
                ret = cam.MV_CC_OpenDevice(MV_ACCESS_ExclusiveWithSwitch, 0)
            if ret != 0:
                raise RuntimeError(f"OpenDevice failed, ret=0x{ret:08x}")
            opened = True

            if dev_info.nTLayerType == MV_GIGE_DEVICE:
                pkt = cam.MV_CC_GetOptimalPacketSize()
                if int(pkt) > 0:
                    cam.MV_CC_SetIntValue("GevSCPSPacketSize", int(pkt))

            self._try_set_int(cam, "Width", HIK_FRAME_WIDTH)
            self._try_set_int(cam, "Height", HIK_FRAME_HEIGHT)
            self._try_set_float(cam, "ExposureTime", HIK_EXPOSURE_US)
            self._try_set_float(cam, "Gain", HIK_GAIN_DB)
            self._try_set_enum(cam, "TriggerMode", 0)
            if HIK_FPS_TARGET > 0:
                self._try_set_float(
                    cam, "AcquisitionFrameRate", HIK_FPS_TARGET)
                try:
                    cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
                except Exception:
                    pass

            payload = MVCC_INTVALUE()
            ret = cam.MV_CC_GetIntValue("PayloadSize", payload)
            if ret != 0:
                raise RuntimeError(f"PayloadSize failed, ret=0x{ret:08x}")
            data_buf = (c_ubyte * payload.nCurValue)()
            frame_info = MV_FRAME_OUT_INFO_EX()

            ret = cam.MV_CC_StartGrabbing()
            if ret != 0:
                raise RuntimeError(f"StartGrabbing failed, ret=0x{ret:08x}")
            grabbing = True
            self.status.started = True

            while not self.stop_event.is_set():
                ret = cam.MV_CC_GetOneFrameTimeout(
                    data_buf, payload.nCurValue, frame_info, 1000)
                if ret != 0:
                    continue

                self.status.frames += 1
                self.status.last_shape = (
                    f"{frame_info.nWidth}x{frame_info.nHeight}"
                )
        except Exception as exc:
            self.status.error = str(exc)
        finally:
            if cam is not None:
                for should_call, fn_name in (
                    (grabbing, "MV_CC_StopGrabbing"),
                    (opened, "MV_CC_CloseDevice"),
                    (handle_created, "MV_CC_DestroyHandle"),
                ):
                    if not should_call:
                        continue
                    try:
                        getattr(cam, fn_name)()
                    except Exception as exc:
                        self.status.error = self.status.error or str(exc)
            try:
                MvCamera.MV_CC_Finalize()
            except Exception:
                pass
            self.status.stopped = True

    @staticmethod
    def _try_set_int(cam, key, value):
        if value <= 0:
            return
        try:
            cam.MV_CC_SetIntValue(key, int(value))
        except Exception:
            pass

    @staticmethod
    def _try_set_float(cam, key, value):
        try:
            cam.MV_CC_SetFloatValue(key, float(value))
        except Exception:
            pass

    @staticmethod
    def _try_set_enum(cam, key, value):
        try:
            cam.MV_CC_SetEnumValue(key, int(value))
        except Exception:
            pass


def print_environment():
    print("=" * 72)
    print("Concurrent Basler + Hikrobot camera stream test")
    print("=" * 72)
    print(f"TEST_DURATION_SEC = {TEST_DURATION_SEC}")
    print(f"BASLER_INDEX      = {BASLER_INDEX}")
    print(f"HIK_INDEX         = {HIK_INDEX}")
    print(f"HIK_FRAME_WIDTH   = {HIK_FRAME_WIDTH}")
    print(f"HIK_FRAME_HEIGHT  = {HIK_FRAME_HEIGHT}")
    print(f"HIK_EXPOSURE_US   = {HIK_EXPOSURE_US}")
    print(f"HIK_GAIN_DB       = {HIK_GAIN_DB}")
    print(f"HIK_FPS_TARGET    = {HIK_FPS_TARGET}")
    print(f"LD_LIBRARY_PATH   = {os.environ.get('LD_LIBRARY_PATH', '')}")
    if not HAS_MVS:
        print("MVS SDK status    = unavailable")
        print(mvs_diagnostic())
    else:
        print("MVS SDK status    = available")
    print("=" * 72, flush=True)


def log_status(elapsed, basler_status, hik_status):
    print(
        f"[{elapsed:5.1f}s] "
        f"BASLER frames={basler_status.frames:<6} "
        f"shape={basler_status.last_shape:<12} "
        f"started={basler_status.started} "
        f"error={basler_status.error or '-'} | "
        f"HIKROBOT frames={hik_status.frames:<6} "
        f"shape={hik_status.last_shape:<12} "
        f"started={hik_status.started} "
        f"error={hik_status.error or '-'}",
        flush=True,
    )


def main():
    print_environment()

    stop_event = threading.Event()
    basler_status = StreamStatus("BASLER")
    hik_status = StreamStatus("HIKROBOT")

    basler_worker = BaslerWorker(stop_event, basler_status)
    hik_worker = HikrobotWorker(stop_event, hik_status)

    print("[MAIN] starting both camera workers", flush=True)
    basler_worker.start()
    hik_worker.start()

    start = time.monotonic()
    try:
        while True:
            elapsed = time.monotonic() - start
            log_status(elapsed, basler_status, hik_status)

            if elapsed >= TEST_DURATION_SEC:
                break
            if basler_status.error or hik_status.error:
                break
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[MAIN] interrupted by user", flush=True)
    finally:
        stop_event.set()
        basler_worker.join(timeout=5)
        hik_worker.join(timeout=5)

    print("=" * 72)
    print("Final result")
    print("=" * 72)
    log_status(time.monotonic() - start, basler_status, hik_status)

    basler_ok = basler_status.frames > 0 and basler_status.error is None
    hik_ok = hik_status.frames > 0 and hik_status.error is None
    both_ok = basler_ok and hik_ok

    print(f"BASLER   : {'OK' if basler_ok else 'FAIL'}")
    print(f"HIKROBOT : {'OK' if hik_ok else 'FAIL'}")
    print(f"OVERALL  : {'OK - both streams received frames' if both_ok else 'FAIL'}")
    return 0 if both_ok else 1


if __name__ == "__main__":
    sys.exit(main())
