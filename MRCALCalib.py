#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MRCALCalib.py — Camera calibration with mrcal + homography (px → mm).

STEPS
  1. Read the checkerboard guide printed at startup
  2. Collect images interactively (camera) or point to a folder
  3. Run mrcal calibration — all params shown
  4. Homography calibration for mm/px mapping
  5. Save  calibration.npz  +  homography.npz

INSTALL mrcal
  pip install mrcal          (Linux, prebuilt wheels)
  or: https://mrcal.secretsauce.net/install.html

Usage
  python MRCALCalib.py                      # interactive camera capture
  python MRCALCalib.py --images ./calib_imgs  # use existing folder
  python MRCALCalib.py --homo-only          # skip camera calib, only homography
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ══════════════════════════ CONFIGURATION ════════════════════════════════════
# Checkerboard inner corners (cols × rows) — NOT the number of squares
BOARD_COLS      = 11       # inner corners along width
BOARD_ROWS      = 9        # inner corners along height
SQUARE_MM       = 4.85     # physical size of one square in mm

# Calibration quality
MIN_IMAGES      = 30       # minimum accepted images
TARGET_IMAGES   = 100      # mrcal recommends ~100 usable frames
MRCAL_LENSMODEL = "LENSMODEL_OPENCV8"   # 8-param rational model (recommended)
#                   LENSMODEL_OPENCV4   → basic 4-param (less accurate)
#                   LENSMODEL_SPLINED_STEREOGRAPHIC → very accurate, slow

# Camera (used only when capturing live)
CAM_INDEX       = 0
CAM_WIDTH       = 2448
CAM_HEIGHT      = 2048
CAM_EXPOSURE_US = 10000.0
CAM_GAIN_DB     = 1.0

# Homography checkerboard (can differ from camera calib board)
# Place this board FLAT in the work area, filling the FOV
# Inner corners = number of SQUARES - 1  (NOT the number of squares)
HOMO_BOARD_COLS = 10        # inner corners along width  (7 squares → 6)
HOMO_BOARD_ROWS = 9        # inner corners along height (6 squares → 5)
HOMO_SQUARE_MM  = 12.3     # physical square size in mm — measure with calipers!

# Output
CALIB_OUT       = "calibration.npz"
HOMO_OUT        = "homography.npz"
CAPTURE_DIR     = "Calib"       # checkerboard images saved/loaded here
HOMO_DIR        = "HomoCalib"   # homography reference images loaded from here
# ═════════════════════════════════════════════════════════════════════════════


# ── Checkerboard guide ────────────────────────────────────────────────────────
GUIDE = """
╔══════════════════════════════════════════════════════════════════════════════╗
║     HOW TO TAKE CHECKERBOARD PICTURES FOR mrcal  (from mrcal docs)        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  BEFORE YOU START — LOCK THE LENS                                           ║
║  • Fix focus, aperture, and zoom BEFORE capturing any image                ║
║  • Moving the focus or aperture ring changes intrinsics — if you touch     ║
║    the lens after capturing, you must start over completely                 ║
║  • Use a deep depth-of-field (e.g. F/8–F/22) so close and far shots       ║
║    are both sharp without refocusing                                        ║
║                                                                              ║
║  BOARD — USE A LARGE, RIGID BOARD                                           ║
║  • Bigger is better — aim to fill the frame in close-up shots              ║
║  • Backing MUST be flat and rigid: aluminum honeycomb (best) or            ║
║    foam board. Do NOT use paper taped to a wall — it warps                 ║
║  • Matte surface only — glossy causes glare and biases corner detection    ║
║  • Measure square size with calipers to confirm accuracy                   ║
║                                                                              ║
║  HOW MANY IMAGES  →  aim for ~100 usable frames                            ║
║  • mrcal auto-discards frames where corners are not found, so over-        ║
║    shooting is fine and encouraged                                          ║
║  • Fewer images = higher uncertainty; 30 is an absolute minimum            ║
║                                                                              ║
║  WHAT POSES TO CAPTURE (the "dance"):                                       ║
║                                                                              ║
║  1. CLOSE-UPS — board fills the entire frame                                ║
║     Move board to all positions: center, top-left, top-right,              ║
║     bottom-left, bottom-right corners of the image                         ║
║     ★ Edges and corners of the image are the hardest to cover —            ║
║       deliberately push the board to the frame boundary                    ║
║                                                                             ║
║  2. OBLIQUE ANGLES — tilt ~45° in every direction                          ║
║     • Tilt top toward camera  (~45°)                                       ║
║     • Tilt bottom toward camera (~45°)                                     ║
║     • Tilt left side toward camera (~45°)                                  ║
║     • Tilt right side toward camera (~45°)                                 ║
║     • Combine: tilt diagonally (top-left, top-right, etc.)                 ║
║     Repeat each tilt at several positions across the frame                 ║
║                                                                             ║
║  3. VARIED DISTANCES — close, medium, far                                  ║
║     Close-ups constrain focal length; farther shots constrain distortion   ║
║                                                                             ║
║  MOTION BLUR & ROLLING SHUTTER                                              ║
║  • Use fast shutter speed — motion blur biases corner detection            ║
║  • Keep camera AND board completely stationary during each capture         ║
║  • Use bright, even lighting to allow fast exposure without noise          ║
║                                                                             ║
║  COVERAGE CHECK — after collecting images, mrcal will show uncertainty     ║
║  maps. Regions with high uncertainty need more shots in those areas        ║
║                                                                             ║
║  ✘ Don't use fewer than 30 images                                          ║
║  ✘ Don't cluster all shots at one distance or angle                        ║
║  ✘ Don't touch the lens between shots                                      ║
║  ✘ Don't use a flexible or foam-only backed board                          ║
║                                                                             ║
║  BOARD PATTERN (this script)                                                ║
║  • 11 × 8 inner corners  (12 × 9 squares)                                 ║
║  • Square size: 25 mm                                                       ║
║  • Edit BOARD_COLS / BOARD_ROWS / SQUARE_MM at top of file to match yours ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""


# ── mrcal import ──────────────────────────────────────────────────────────────
try:
    import mrcal
    MRCAL_OK = True
except ImportError:
    MRCAL_OK = False


# ── Hikrobot camera ───────────────────────────────────────────────────────────
def open_hik_camera():
    try:
        from hik_cam import HikCamera
        cam = HikCamera(
            index=CAM_INDEX,
            frame_width=CAM_WIDTH,
            frame_height=CAM_HEIGHT,
            exposure_us=CAM_EXPOSURE_US,
            gain_db=CAM_GAIN_DB,
        ).open().start()
        # Wait for first frame
        for _ in range(30):
            if cam.read() is not None:
                break
            time.sleep(0.1)
        return cam
    except Exception as e:
        print(f"Hikrobot camera failed: {e}")
        return None


# ── Corner detection ──────────────────────────────────────────────────────────
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)

def find_corners(gray):
    """Return refined corners or None."""
    found, corners = cv2.findChessboardCorners(
        gray, (BOARD_COLS, BOARD_ROWS),
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if not found:
        return None
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRITERIA)


def object_points_3d():
    """3-D board corner positions (Z=0 plane) in mm."""
    pts = np.zeros((BOARD_ROWS * BOARD_COLS, 3), np.float32)
    pts[:, :2] = np.mgrid[0:BOARD_COLS, 0:BOARD_ROWS].T.reshape(-1, 2)
    pts *= SQUARE_MM
    return pts


# ── Live capture session ──────────────────────────────────────────────────────
def capture_session():
    """Interactively capture checkerboard images. Returns list of BGR images."""
    print("\n[CAPTURE] Opening camera...")
    cam = open_hik_camera()
    use_hik = cam is not None

    if not use_hik:
        print("[CAPTURE] Trying OpenCV fallback camera...")
        cap = cv2.VideoCapture(CAM_INDEX)
        if not cap.isOpened():
            sys.exit("No camera available.")

    os.makedirs(CAPTURE_DIR, exist_ok=True)
    images = []
    print(f"\n[CAPTURE] Controls:  SPACE = save frame  |  Q = done\n"
          f"          Target: {TARGET_IMAGES} images  (min {MIN_IMAGES})")

    while True:
        frame = cam.read() if use_hik else cap.read()[1]
        if frame is None:
            continue

        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners = find_corners(gray)

        display = cv2.resize(frame.copy(), (1024, int(1024 * frame.shape[0] / frame.shape[1])))
        status  = f"Saved: {len(images)}/{TARGET_IMAGES}"

        if corners is not None:
            small = cv2.resize(gray, (1024, int(1024 * gray.shape[0] / gray.shape[1])))
            scale = 1024 / frame.shape[1]
            sc    = (corners * scale).astype(np.float32)
            cv2.drawChessboardCorners(display, (BOARD_COLS, BOARD_ROWS), sc, True)
            color = (0, 220, 0)
            msg   = "DETECTED — press SPACE to save"
        else:
            color = (0, 60, 220)
            msg   = "Not detected"

        cv2.putText(display, status, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(display, msg, (10, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imshow("Calibration capture  [SPACE=save  Q=done]", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' ') and corners is not None:
            images.append(frame.copy())
            fname = os.path.join(CAPTURE_DIR, f"calib_{len(images):03d}.png")
            cv2.imwrite(fname, frame)
            print(f"  Saved {fname}  ({len(images)}/{TARGET_IMAGES})")
        elif key == ord('q') or key == 27:
            break

    cv2.destroyAllWindows()
    if use_hik:
        cam.stop()
    else:
        cap.release()

    return images


# ── Load images from folder ───────────────────────────────────────────────────
def load_images(folder):
    exts  = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in exts)
    imgs  = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is not None:
            imgs.append(img)
    print(f"Loaded {len(imgs)} images from {folder}")
    return imgs


# ── Detect corners in all images ──────────────────────────────────────────────
def detect_all(images):
    obj_pts = object_points_3d()
    good_imgs, all_obj, all_img, imgsizes = [], [], [], []

    print(f"\n[DETECT] Checking {len(images)} images for {BOARD_COLS}×{BOARD_ROWS} corners...")
    for i, img in enumerate(images):
        gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners = find_corners(gray)
        if corners is not None:
            good_imgs.append(img)
            all_obj.append(obj_pts)
            all_img.append(corners)
            imgsizes.append((gray.shape[1], gray.shape[0]))
            print(f"  [{i+1:3d}] OK   {gray.shape[1]}×{gray.shape[0]}")
        else:
            print(f"  [{i+1:3d}] FAIL — corners not found")

    print(f"\n  Accepted: {len(good_imgs)} / {len(images)}")
    if len(good_imgs) < MIN_IMAGES:
        sys.exit(f"Too few images ({len(good_imgs)} < {MIN_IMAGES}). Collect more.")

    return good_imgs, all_obj, all_img, imgsizes


# ── mrcal calibration via CLI (version-agnostic) ─────────────────────────────
def calibrate_mrcal(all_obj, all_img, imgsize):
    """
    Run mrcal-calibrate-cameras CLI with pre-detected corners.
    Works with all mrcal versions — avoids Python API version mismatches.
    Returns a mrcal.cameramodel object.
    """
    import tempfile

    w, h = imgsize
    print(f"\n[mrcal] Calibrating with {MRCAL_LENSMODEL}  ({len(all_img)} frames)...")

    # Check CLI is available
    if shutil.which("mrcal-calibrate-cameras") is None:
        raise RuntimeError(
            "mrcal-calibrate-cameras not found in PATH.\n"
            "Install: sudo apt install mrcal"
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        # Write detected corners in mrcal vnl format:
        #   # filename x y level
        # level=0 means full-resolution (no pyramid downscaling)
        corners_path = os.path.join(tmpdir, "corners.vnl")
        with open(corners_path, "w") as f:
            f.write("# filename x y level\n")
            for i, corners in enumerate(all_img):
                fname = f"frame{i:06d}.png"
                for pt in corners.reshape(-1, 2):
                    f.write(f"{fname} {pt[0]:.6f} {pt[1]:.6f} 0\n")

        cmd = [
            "mrcal-calibrate-cameras",
            "--corners-cache",    corners_path,
            "--lensmodel",        MRCAL_LENSMODEL,
            "--object-spacing",   str(SQUARE_MM),
            "--object-width-n",   str(BOARD_COLS),
            "--object-height-n",  str(BOARD_ROWS),
            "--imagersize",       f"{w}x{h}",
            "--outdir",           tmpdir,
            "--observed-pixel-uncertainty", "1.0",
        ]

        print(f"  $ {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            raise RuntimeError(
                f"mrcal-calibrate-cameras exited {result.returncode}\n"
                f"--- stderr ---\n{result.stderr[-1000:]}\n"
                f"--- stdout ---\n{result.stdout[-500:]}"
            )

        if result.stdout:
            print(result.stdout.rstrip())

        # Find output .cameramodel file
        model_files = sorted(Path(tmpdir).glob("*.cameramodel"))
        if not model_files:
            raise RuntimeError(
                "No .cameramodel file produced.\n"
                f"stdout: {result.stdout[-400:]}"
            )

        # Copy to working directory so it persists
        dest = "calibration_mrcal.cameramodel"
        shutil.copy(str(model_files[0]), dest)

        return mrcal.cameramodel(dest)


# ── OpenCV calibration fallback ───────────────────────────────────────────────
def calibrate_opencv(all_obj, all_img, imgsize):
    w, h = imgsize
    print(f"\n[OpenCV] Calibrating ({len(all_img)} frames)...")
    flags = (cv2.CALIB_RATIONAL_MODEL)   # 8-param distortion

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        all_obj, all_img, (w, h), None, None, flags=flags
    )
    return rms, K, dist, rvecs, tvecs


# ── Print mrcal results ───────────────────────────────────────────────────────
def print_mrcal_results(model):
    intr   = model.intrinsics()
    lm     = intr[0]
    params = intr[1]

    print("\n" + "═"*60)
    print("  mrcal CALIBRATION RESULTS")
    print("═"*60)
    print(f"  Lens model : {lm}")
    imgsz = model.imagersize()
    print(f"  Image size : {imgsz[0]} × {imgsz[1]} px")

    # All lens models start with: fx, fy, cx, cy
    fx, fy, cx, cy = params[:4]
    print(f"\n  Intrinsics")
    print(f"    fx = {fx:.4f} px")
    print(f"    fy = {fy:.4f} px")
    print(f"    cx = {cx:.4f} px   (ideal: {imgsz[0]/2:.1f})")
    print(f"    cy = {cy:.4f} px   (ideal: {imgsz[1]/2:.1f})")

    dist_names = {
        "LENSMODEL_OPENCV4": ["k1","k2","p1","p2"],
        "LENSMODEL_OPENCV5": ["k1","k2","p1","p2","k3"],
        "LENSMODEL_OPENCV8": ["k1","k2","p1","p2","k3","k4","k5","k6"],
        "LENSMODEL_OPENCV12":["k1","k2","p1","p2","k3","k4","k5","k6","s1","s2","s3","s4"],
    }
    names = dist_names.get(lm, [f"d{i}" for i in range(len(params)-4)])
    dist_vals = params[4:]
    print(f"\n  Distortion coefficients ({lm})")
    for name, val in zip(names, dist_vals):
        print(f"    {name:4s} = {val: .8f}")

    # Reprojection stats via mrcal
    try:
        stats = mrcal.calibration_object_point_positions(model)
        print(f"\n  Calibration object warp (board flatness):")
        warp = model.calobject_warp()
        if warp is not None:
            print(f"    warp[0] = {warp[0]:.4f} mm")
            print(f"    warp[1] = {warp[1]:.4f} mm")
    except Exception:
        pass

    # Uncertainty at center (mrcal's key metric)
    try:
        q_cam = np.array([[cx, cy]])
        sigma = mrcal.projection_uncertainty(
            q_cam,
            model=model,
            what="worstdirection-stdev",
        )
        print(f"\n  Projection uncertainty at image center")
        print(f"    worst-dir stdev = {float(sigma):.4f} px  (lower is better)")
    except Exception:
        pass

    print("═"*60)


# ── Print OpenCV results ──────────────────────────────────────────────────────
def print_opencv_results(rms, K, dist, imgsize):
    w, h = imgsize
    print("\n" + "═"*60)
    print("  OpenCV CALIBRATION RESULTS  (mrcal not available)")
    print("═"*60)
    print(f"  Image size     : {w} × {h} px")
    print(f"  RMS reprojection error : {rms:.4f} px  (target < 0.5)")
    print(f"\n  Intrinsics")
    print(f"    fx = {K[0,0]:.4f} px")
    print(f"    fy = {K[1,1]:.4f} px")
    print(f"    cx = {K[0,2]:.4f} px   (ideal: {w/2:.1f})")
    print(f"    cy = {K[1,2]:.4f} px   (ideal: {h/2:.1f})")
    d = dist.ravel()
    labels = ["k1","k2","p1","p2","k3","k4","k5","k6"]
    print(f"\n  Distortion coefficients")
    for i, v in enumerate(d):
        lbl = labels[i] if i < len(labels) else f"d{i}"
        print(f"    {lbl:4s} = {v: .8f}")

    # Per-view reprojection error
    print("\n  Per-image RMS (should all be < 1.0 px):")
    print("    (Re-run with --show-per-view for full list)")
    print("═"*60)


def per_view_errors(all_obj, all_img, K, dist, rvecs, tvecs):
    errs = []
    for i, (op, ip, rv, tv) in enumerate(zip(all_obj, all_img, rvecs, tvecs)):
        proj, _ = cv2.projectPoints(op, rv, tv, K, dist)
        err = float(np.sqrt(np.mean((ip - proj)**2)))
        errs.append(err)
        flag = "  ⚠ BAD" if err > 1.0 else ""
        print(f"    [{i+1:3d}]  {err:.4f} px{flag}")
    print(f"    Overall RMS: {np.sqrt(np.mean(np.array(errs)**2)):.4f} px")


# ── Save calibration ──────────────────────────────────────────────────────────
def save_calibration(K, dist, imgsize, rms=None, source="mrcal"):
    w, h = imgsize
    np.savez(CALIB_OUT, K=K, dist=dist,
             img_size=np.array([w, h]),
             rms=np.array(rms if rms is not None else -1.0),
             source=np.array([source]))
    print(f"\n  Saved → {CALIB_OUT}")


# ── Robust corner detection for homography board ──────────────────────────────
def _detect_homo_corners(gray, cols, rows):
    """
    Try progressively harder preprocessing strategies until corners are found.
    Returns (True, corners) or (False, None).
    """
    board = (cols, rows)

    # Flag sets to try in order
    flag_sets = [
        # Standard — works for clean high-contrast boards
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
        # Add FILTER_QUADS — helps when squares touch image boundary
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FILTER_QUADS,
        # Normalize only — avoids over-thresholding bright/dark images
        cv2.CALIB_CB_NORMALIZE_IMAGE,
        # Fast check — different internal path
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK,
    ]

    def _try(img, label):
        for flags in flag_sets:
            found, corners = cv2.findChessboardCorners(img, board, flags)
            if found:
                print(f"  Found with: {label}")
                return True, corners
        # Also try findChessboardCornersSB (more robust, OpenCV 4+)
        try:
            found, corners = cv2.findChessboardCornersSB(
                img, board,
                cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY,
            )
            if found:
                print(f"  Found with: {label} + SB exhaustive")
                return True, corners
        except Exception:
            pass
        return False, None

    # Strategy 1 — raw gray
    print("  Trying raw image...", end=" ", flush=True)
    ok, c = _try(gray, "raw")
    if ok:
        return True, c

    # Strategy 2 — CLAHE (fixes uneven lighting / low contrast)
    print("  Trying CLAHE...", end=" ", flush=True)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    ok, c = _try(clahe.apply(gray), "CLAHE")
    if ok:
        return True, c

    # Strategy 3 — Gaussian blur (removes noise / screen pixel pattern)
    print("  Trying blur...", end=" ", flush=True)
    ok, c = _try(cv2.GaussianBlur(gray, (5, 5), 0), "Gaussian blur")
    if ok:
        return True, c

    # Strategy 4 — CLAHE + blur combined
    print("  Trying CLAHE + blur...", end=" ", flush=True)
    ok, c = _try(cv2.GaussianBlur(clahe.apply(gray), (5, 5), 0), "CLAHE+blur")
    if ok:
        return True, c

    # Strategy 5 — add white border so edge corners aren't clipped
    print("  Trying with added border...", end=" ", flush=True)
    pad    = 40
    padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad,
                                cv2.BORDER_CONSTANT, value=255)
    ok, c = _try(padded, "padded")
    if ok:
        # Shift corners back by the padding offset
        c[:, 0, 0] -= pad
        c[:, 0, 1] -= pad
        return True, c

    # Strategy 6 — downscale (helps with very high-res images)
    for scale in (0.5, 0.25):
        print(f"  Trying at {int(scale*100)}% scale...", end=" ", flush=True)
        small = cv2.resize(gray, None, fx=scale, fy=scale)
        ok, c = _try(small, f"scale {scale}")
        if ok:
            c /= scale   # scale corners back to original resolution
            return True, c

    print()
    return False, None


# ── Homography calibration ────────────────────────────────────────────────────
def homography_calibration(K, dist):
    """
    Compute px → mm homography from a checkerboard placed flat in the FOV.

    Board config: HOMO_BOARD_COLS × HOMO_BOARD_ROWS, HOMO_SQUARE_MM per square.
    Image loaded automatically from HomoCalib/ folder.
    """
    print("\n" + "═"*60)
    print("  HOMOGRAPHY CALIBRATION  (px → mm)")
    print("═"*60)
    print(f"""
  Board : {HOMO_BOARD_COLS} × {HOMO_BOARD_ROWS} inner corners
          {HOMO_SQUARE_MM} mm per square
  Folder: {HOMO_DIR}/

  Place the homography checkerboard FLAT in the work area,
  filling as much of the FOV as possible, then take one photo
  and put it in {HOMO_DIR}/  before continuing.
""")

    # Load reference image from HomoCalib/
    exts      = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    homo_dir  = Path(HOMO_DIR)
    homo_imgs = sorted(p for p in homo_dir.iterdir()
                       if p.suffix.lower() in exts) if homo_dir.exists() else []

    if not homo_imgs:
        print(f"  {HOMO_DIR}/ is empty — capturing from camera.")
        ref_img = _grab_one_frame()
    elif len(homo_imgs) == 1:
        chosen  = homo_imgs[0]
        print(f"  Using: {chosen.name}")
        ref_img = cv2.imread(str(chosen))
    else:
        print(f"  Found {len(homo_imgs)} images in {HOMO_DIR}/:")
        for i, p in enumerate(homo_imgs):
            print(f"    [{i}] {p.name}")
        idx_s   = input("  Choose index [0]: ").strip()
        chosen  = homo_imgs[int(idx_s) if idx_s.isdigit() else 0]
        ref_img = cv2.imread(str(chosen))

    if ref_img is None:
        sys.exit("Cannot read homography reference image.")

    # Undistort with calibrated camera model
    h_img, w_img = ref_img.shape[:2]
    new_K, _     = cv2.getOptimalNewCameraMatrix(K, dist, (w_img, h_img), 1)
    ref_und      = cv2.undistort(ref_img, K, dist, None, new_K)

    # Detect homography checkerboard corners — multi-strategy robust detection
    gray    = cv2.cvtColor(ref_und, cv2.COLOR_BGR2GRAY)
    found, corners = _detect_homo_corners(gray, HOMO_BOARD_COLS, HOMO_BOARD_ROWS)
    if not found:
        print(f"\n  ERROR: Could not detect {HOMO_BOARD_COLS}×{HOMO_BOARD_ROWS} "
              f"checkerboard after all attempts.")
        print("  Tips:")
        print("   • Count inner corners carefully: SQUARES-1 per side")
        print("   • All corners must be fully visible (no clipping at edges)")
        print("   • Avoid glare, reflections, or motion blur")
        print("   • Try better lighting or a different camera exposure")
        return

    corners = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), CRITERIA)
    px_arr  = corners.reshape(-1, 2).astype(np.float32)

    # Real-world mm positions of the same corners (Z=0 plane)
    mm_grid        = np.zeros((HOMO_BOARD_ROWS * HOMO_BOARD_COLS, 2), np.float32)
    mm_grid[:, :2] = np.mgrid[0:HOMO_BOARD_COLS, 0:HOMO_BOARD_ROWS].T.reshape(-1, 2)
    mm_arr         = (mm_grid * HOMO_SQUARE_MM).astype(np.float32)

    print(f"  Detected {len(px_arr)} corners.")

    # Show detected corners before computing homography
    disp = ref_und.copy()
    cv2.drawChessboardCorners(disp, (HOMO_BOARD_COLS, HOMO_BOARD_ROWS), corners, True)
    cv2.putText(disp, f"{HOMO_BOARD_COLS}x{HOMO_BOARD_ROWS} corners detected",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    _show_small(disp, "Detected homography corners  (any key to continue)")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Compute homography
    H, mask = cv2.findHomography(px_arr, mm_arr, cv2.RANSAC, 2.0)
    inliers = int(mask.sum())

    # Reprojection error
    px_h    = np.concatenate([px_arr, np.ones((len(px_arr), 1))], axis=1)
    mm_proj = (H @ px_h.T).T
    mm_proj = mm_proj[:, :2] / mm_proj[:, 2:3]
    errs    = np.linalg.norm(mm_proj - mm_arr, axis=1)

    print(f"\n  Homography computed:")
    print(f"    Inliers              : {inliers} / {len(px_arr)}")
    print(f"    Reprojection error   : mean {errs.mean():.4f} mm  "
          f"max {errs.max():.4f} mm")
    print(f"    px per mm (approx)   : "
          f"{np.linalg.norm(H[:2, :2], axis=0).mean():.4f} px/mm")

    # Preview: draw reprojected mm grid back onto image
    _homo_preview(ref_und, H, px_arr, mm_arr)

    ok = input("\n  Save homography? [Y/n]: ").strip().lower()
    if ok != "n":
        np.savez(HOMO_OUT, H=H)
        print(f"  Saved → {HOMO_OUT}")
    else:
        print("  Homography NOT saved.")


def _grab_one_frame():
    cam = open_hik_camera()
    if cam:
        time.sleep(0.3)
        frame = cam.read()
        cam.stop()
        if frame is not None:
            return frame
    cap = cv2.VideoCapture(CAM_INDEX)
    for _ in range(5):
        ret, f = cap.read()
        if ret:
            cap.release()
            return f
    cap.release()
    sys.exit("Cannot grab reference frame from camera.")


def _show_small(img, title, max_w=1280):
    h, w = img.shape[:2]
    scale = min(1.0, max_w / w)
    disp  = cv2.resize(img, (int(w*scale), int(h*scale)))
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.imshow(title, disp)


def _homo_preview(img, H, px_pts, mm_pts):
    """Draw detected corners (green) and reprojected corners (red) for comparison."""
    disp  = img.copy()
    H_inv = np.linalg.inv(H)   # mm → px

    for (px, py), (mx, my) in zip(px_pts, mm_pts):
        # Detected corner
        cv2.circle(disp, (int(px), int(py)), 6, (0, 220, 0), -1)
        # Reprojected from mm back to px
        mm_h  = np.array([mx, my, 1.0])
        px_re = H_inv @ mm_h
        px_re = px_re[:2] / px_re[2]
        cv2.circle(disp, (int(px_re[0]), int(px_re[1])), 4, (0, 60, 255), -1)

    cv2.putText(disp, "Green = detected   Red = reprojected from mm",
                (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    _show_small(disp, "Homography reprojection check  (any key to close)")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print(GUIDE)

    parser = argparse.ArgumentParser(description="mrcal + homography calibration")
    parser.add_argument("--images",       default=CAPTURE_DIR,
                        help=f"Folder of checkerboard images (default: {CAPTURE_DIR})")
    parser.add_argument("--homo-only",    action="store_true",
                        help="Skip camera calibration, only run homography")
    parser.add_argument("--show-per-view", action="store_true",
                        help="Print per-image reprojection errors")
    parser.add_argument("--lensmodel",    default=MRCAL_LENSMODEL,
                        help=f"mrcal lens model (default: {MRCAL_LENSMODEL})")
    args = parser.parse_args()

    if not MRCAL_OK:
        print("⚠  mrcal not found — falling back to OpenCV rational model.")
        print("   Install: pip install mrcal\n")

    K = dist = None

    if not args.homo_only:
        # ── Collect images ─────────────────────────────────────────────────
        calib_folder = Path(args.images)
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
        existing = [p for p in calib_folder.iterdir()
                    if p.suffix.lower() in exts] if calib_folder.exists() else []

        if existing:
            print(f"  Found {len(existing)} image(s) in {calib_folder}/")
            images = load_images(str(calib_folder))
        else:
            print(f"  {calib_folder}/ is empty — starting live capture.")
            print(f"  Captured images will be saved to {calib_folder}/")
            input("  Press ENTER to open camera...\n  > ")
            images = capture_session()

        if len(images) == 0:
            sys.exit("No images collected.")

        # ── Detect corners ─────────────────────────────────────────────────
        good_imgs, all_obj, all_img, imgsizes = detect_all(images)
        imgsize = imgsizes[0]

        # ── Calibrate ──────────────────────────────────────────────────────
        if MRCAL_OK:
            try:
                model = calibrate_mrcal(all_obj, all_img, imgsize)

                # Extract OpenCV-compatible params from mrcal model
                intr   = model.intrinsics()
                params = intr[1]
                fx, fy, cx, cy = params[:4]
                K    = np.array([[fx, 0, cx],
                                 [0, fy, cy],
                                 [0,  0,  1]], dtype=np.float64)
                dist = np.array(params[4:], dtype=np.float64).reshape(1, -1)

                print_mrcal_results(model)

                if args.show_per_view:
                    print("\n  Per-view reprojection errors (OpenCV re-check):")
                    _, _, _, rvecs, tvecs = calibrate_opencv(all_obj, all_img, imgsize)
                    per_view_errors(all_obj, all_img, K, dist, rvecs, tvecs)

                # mrcal native model save (optional)
                model.write("calibration_mrcal.cameramodel")
                print("  Saved → calibration_mrcal.cameramodel  (native mrcal format)")

                rms_val = None
                source  = f"mrcal/{args.lensmodel}"

            except Exception as e:
                print(f"\n  mrcal calibration failed: {e}")
                print("  Falling back to OpenCV...\n")
                MRCAL_OK_local = False
        else:
            MRCAL_OK_local = False

        if not MRCAL_OK or K is None:
            rms_val, K, dist, rvecs, tvecs = calibrate_opencv(all_obj, all_img, imgsize)
            print_opencv_results(rms_val, K, dist, imgsize)
            if args.show_per_view:
                print("\n  Per-view reprojection errors:")
                per_view_errors(all_obj, all_img, K, dist, rvecs, tvecs)
            source = "opencv/CALIB_RATIONAL_MODEL"

        save_calibration(K, dist, imgsize, rms=rms_val, source=source)

    else:
        # Load existing calibration
        if not Path(CALIB_OUT).exists():
            sys.exit(f"--homo-only requires existing {CALIB_OUT}. "
                     "Run camera calibration first.")
        d    = np.load(CALIB_OUT)
        K    = d["K"]
        dist = d["dist"]
        print(f"Loaded calibration from {CALIB_OUT}")

    # ── Homography ─────────────────────────────────────────────────────────────
    do_homo = input("\n  Run homography calibration (px → mm)? [Y/n]: ").strip().lower()
    if do_homo != "n":
        homography_calibration(K, dist)

    print("\n  All done.")
    print(f"  calibration.npz → used by gui_main.py / capture_infer.py")
    print(f"  homography.npz  → enables mm measurements")
    if MRCAL_OK:
        print(f"  calibration_mrcal.cameramodel → native mrcal format")


if __name__ == "__main__":
    main()
