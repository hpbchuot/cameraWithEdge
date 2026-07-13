#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pc_receiver.py — HTTP server that receives results from the Qualcomm AI box.

Run this on your PC before starting ai_box.py on the Qualcomm device.

    pip install flask
    python pc_receiver.py

Results (image + JSON) are saved to SAVE_DIR and printed to the terminal.
"""

import json
import os
from datetime import datetime

from flask import Flask, jsonify, request

# ── CONFIG ───────────────────────────────────────────────────────────────────
LISTEN_HOST = "0.0.0.0"   # listen on all interfaces
LISTEN_PORT = 5050
SAVE_DIR    = "received_results"
# ─────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)


@app.route("/result", methods=["POST"])
def receive_result():
    try:
        # Parse JSON payload
        json_data  = json.loads(request.form["json"])
        image_file = request.files["image"]

        os.makedirs(SAVE_DIR, exist_ok=True)

        img_path  = os.path.join(SAVE_DIR, image_file.filename)
        json_path = img_path.replace(".png", ".json")

        image_file.save(img_path)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)

        _print_result(json_data, img_path, json_path)

        return jsonify({"status": "ok", "saved": img_path})

    except Exception as e:
        print(f"❌ Receive error: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


def _print_result(data, img_path, json_path):
    ts       = data.get("timestamp", "?")
    t_ms     = data.get("process_time_ms", 0)
    total    = data.get("total_nails", 0)
    unit     = data.get("unit", "px")

    print(f"\n{'='*52}")
    print(f"=== KẾT QUẢ NHẬN DẠNG ({ts}) ===")
    print(f"Thời gian xử lý: {t_ms} ms")
    print(f"Tổng số móng: {total}")
    # print(f"File ảnh: {img_path}")
    # print(f"File JSON: {json_path}")
    print("=" * 52)

    for nail in data.get("nails", []):
        idx  = nail["id"]
        conf = nail["confidence"]
        print(f"\n🔹 MÓNG #{idx}:")
        if nail.get("center_mm") and unit == "mm":
            cx, cy = nail["center_mm"]
            w,  h  = nail["size_mm"]
            ang    = nail["angle_mm"]
            print(f"   📍 Tâm   : ({cx}, {cy}) mm")
            print(f"   📏 Size  : {w} x {h} mm")
            print(f"   🔄 Angle : {ang}°")
        # else:
        #     cx, cy = nail["center_px"]
        #     w,  h  = nail["size_px"]
        #     ang    = nail["angle_deg"]
        #     print(f"   📍 Tâm   : ({cx}, {cy}) px")
        #     print(f"   📏 Size  : {w} x {h} px")
        #     print(f"   🔄 Angle : {ang}°")
        # print(f"   🎯 Conf  : {conf}")
        # print("-" * 35)

    path = data.get("robot_path", [])
    if path:
        print(f"\n=== 🦾 ĐƯỜNG ĐI TỐI ƯU CHO ROBOT ===")
        for i, (x, y) in enumerate(path):
            print(f"Bước {i+1}: → ({x}, {y})")

    print()


if __name__ == "__main__":
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"PC Receiver ready on port {LISTEN_PORT}")
    print(f"Saving results to: {os.path.abspath(SAVE_DIR)}/")
    print("Waiting for AI box...\n")
    app.run(host=LISTEN_HOST, port=LISTEN_PORT, debug=False)
