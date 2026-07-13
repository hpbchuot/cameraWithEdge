#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
capture_infer.py — Trigger one capture+inference on model_server.py, save result.

Requires model_server.py to be running first:
    python model_server.py   ← terminal 1 (start once)

Then each time you want a capture:
    python capture_infer.py               ← grab from camera on server
    python capture_infer.py --image x.jpg ← send existing image file
    python capture_infer.py --conf 0.15   ← lower confidence threshold
"""

import argparse
import base64
import json
import os
import sys
from datetime import datetime

import cv2
import numpy as np
import requests

# ══════════════════════════ CONFIGURATION ════════════════════════════════════
SERVER_URL  = "http://127.0.0.1:7070"
RESULT_DIR  = "results"
INFER_CONF  = 0.25
# ═════════════════════════════════════════════════════════════════════════════


def check_server():
    try:
        r    = requests.get(f"{SERVER_URL}/status", timeout=3)
        info = r.json()
        print(f"Server ready — model: {info['model']}  mode: {info['mode']}  camera: {info['camera']}")
        return info
    except requests.exceptions.ConnectionError:
        print(f"ERROR: model_server.py is not running on {SERVER_URL}")
        print("Start it first:  python model_server.py")
        return None


def trigger_capture(conf):
    """Ask the server to grab from its camera and run inference."""
    r = requests.post(
        f"{SERVER_URL}/capture",
        headers={"X-Conf": str(conf)},
        timeout=60,
    )
    if r.status_code != 200:
        sys.exit(f"Server error {r.status_code}: {r.text}")
    return r.json()


def send_image_file(path, conf):
    """Send an existing image file to the server for inference."""
    frame = cv2.imread(path)
    if frame is None:
        sys.exit(f"Cannot read image: {path}")
    print(f"Loaded image: {path}")
    _, img_bytes = cv2.imencode(".png", frame)
    r = requests.post(
        f"{SERVER_URL}/infer",
        data=img_bytes.tobytes(),
        headers={
            "Content-Type": "application/octet-stream",
            "X-Conf":        str(conf),
        },
        timeout=60,
    )
    if r.status_code != 200:
        sys.exit(f"Server error {r.status_code}: {r.text}")
    return r.json()


def save_results(payload, timestamp):
    os.makedirs(RESULT_DIR, exist_ok=True)
    fname = timestamp.strftime("result_%Y%m%d_%H%M%S_%f")

    # Annotated image
    img_path  = os.path.join(RESULT_DIR, fname + ".png")
    img_bytes = base64.b64decode(payload.pop("image_b64"))
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    cv2.imwrite(img_path, img)

    # JSON
    json_data = {
        "timestamp":  timestamp.strftime("%H:%M:%S"),
        "date":       timestamp.strftime("%Y-%m-%d"),
        "image_file": os.path.basename(img_path),
        **payload,
    }
    json_path = os.path.join(RESULT_DIR, fname + ".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    return img_path, json_path, json_data


def print_results(data):
    sep = "=" * 52
    print(f"\n{sep}")
    print(f"  Nails detected : {data['total_nails']}")
    if "capture_time_ms" in data:
        print(f"  Capture time   : {data['capture_time_ms']} ms")
    print(f"  Process time   : {data['process_time_ms']} ms")
    print(f"  Unit           : {data['unit']}")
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

    if data.get("robot_path"):
        print(f"\n  Robot path ({len(data['robot_path'])} points):")
        for i, pt in enumerate(data["robot_path"]):
            print(f"    Step {i+1}: {pt}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Capture + infer via model_server.py")
    parser.add_argument("--image", default=None,
                        help="Send existing image file instead of triggering camera")
    parser.add_argument("--conf",  type=float, default=INFER_CONF,
                        help=f"Confidence threshold (default: {INFER_CONF})")
    args = parser.parse_args()

    info = check_server()
    if info is None:
        sys.exit(1)

    timestamp = datetime.now()

    if args.image:
        payload = send_image_file(args.image, args.conf)
    else:
        if info["camera"] == "none":
            sys.exit("ERROR: Camera not initialized on server. Use --image instead.")
        payload = trigger_capture(args.conf)

    img_path, json_path, json_data = save_results(payload, timestamp)

    print(f"Image : {img_path}")
    print(f"JSON  : {json_path}")
    print_results(json_data)


if __name__ == "__main__":
    main()
