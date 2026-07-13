#!/usr/bin/env python3
"""
Camera Calibration + Homography (pixel → mm).

Normal usage — put images in the right folders and run once:
  python Calib.py

  Calib/        ← many chessboard images (different angles) → calibration.npz
  HomoCalib/    ← ONE image: chessboard flat on nail surface → homography.npz

Manual override:
  python Calib.py homography <image>     # use a specific image for homography
  python Calib.py preview                # side-by-side undistort preview
  python Calib.py undistort <img>        # undistort and save one image
"""

import cv2
import numpy as np
import sys
import os
import glob
from pathlib import Path

# ── Lens calibration board  (Calib/ folder, held at many angles) ─────────────
CHESSBOARD_SIZE = (11, 9)    # (cols, rows) inner corners
SQUARE_SIZE_MM  = 4.85    # mm/square  →  board ~50x60mm

# ── Homography board  (HomoCalib/ folder, flat on nail surface) ───────────────
# FOV = 175x150mm → use 12x10 corners at 13mm → board 169x143mm (97%x95% FOV)
HOMO_CHESSBOARD_SIZE = (10, 9)
HOMO_SQUARE_SIZE_MM  = 12.3

# ── Paths ─────────────────────────────────────────────────────────────────────
CALIB_DIR       = "Calib"       # many images, different angles  → calibration.npz
HOMO_DIR        = "HomoCalib"   # ONE image, board flat on surface → homography.npz
CALIB_FILE      = "calibration.npz"
HOMOGRAPHY_FILE = "homography.npz"

MIN_VALID_IMGS  = 10


# ─────────────────────────────────────────────────────────────────────────────
# Shared corner detector
# ─────────────────────────────────────────────────────────────────────────────

def find_corners(image, pattern=None):
    """Return (corners, gray) if board found, else (None, gray)."""
    if pattern is None:
        pattern = CHESSBOARD_SIZE
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if found:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
    return (corners if found else None), gray


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — lens calibration
# ─────────────────────────────────────────────────────────────────────────────

def _obj_pts():
    """3-D object points for one chessboard view (Z = 0)."""
    pts = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
    pts[:, :2] = (np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]]
                  .T.reshape(-1, 2))
    pts *= SQUARE_SIZE_MM
    return pts


def calibrate_from_dir(img_dir=CALIB_DIR):
    exts = ("*.bmp", "*.BMP", "*.jpg", "*.JPG", "*.png", "*.PNG")
    paths = sorted(set(
        p for ext in exts for p in glob.glob(os.path.join(img_dir, ext))
    ))
    if not paths:
        print(f"No images found in '{img_dir}'")
        sys.exit(1)

    print(f"Found {len(paths)} image(s) in '{img_dir}'")
    print(f"Chessboard: {CHESSBOARD_SIZE[0]}x{CHESSBOARD_SIZE[1]} corners, "
          f"{SQUARE_SIZE_MM} mm/square\n")

    obj_pt = _obj_pts()
    obj_pts, img_pts, img_size = [], [], None
    good = 0

    for path in paths:
        img = cv2.imread(path)
        if img is None:
            print(f"  SKIP (unreadable)  {os.path.basename(path)}")
            continue
        corners, gray = find_corners(img)
        name = os.path.basename(path)
        if corners is not None:
            obj_pts.append(obj_pt)
            img_pts.append(corners)
            img_size = gray.shape[::-1]
            good += 1
            cv2.drawChessboardCorners(img, CHESSBOARD_SIZE, corners, True)
            label, color = f"OK    {name}", (0, 220, 0)
            print(f"  OK    {name}")
        else:
            label, color = f"SKIP  {name}", (0, 60, 220)
            print(f"  SKIP  {name}  (board not detected)")
        cv2.putText(img, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
        cv2.imshow("Lens calibration", _fit(img))
        if cv2.waitKey(400) == 27:
            break

    cv2.destroyAllWindows()
    print(f"\nUsable: {good}/{len(paths)}")
    if good < MIN_VALID_IMGS:
        print(f"Need at least {MIN_VALID_IMGS} valid images (got {good}).")
        sys.exit(1)
    _run_lens_calibration(obj_pts, img_pts, img_size)


def _run_lens_calibration(obj_pts, img_pts, img_size):
    print("\nRunning lens calibration...")
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_pts, img_pts, img_size, None, None)
    errors = [
        cv2.norm(ip, cv2.projectPoints(op, rv, tv, K, dist)[0], cv2.NORM_L2) / len(ip)
        for op, ip, rv, tv in zip(obj_pts, img_pts, rvecs, tvecs)
    ]
    print(f"\nRMS reprojection error : {rms:.4f} px  (good if < 1.0)")
    print(f"Mean per-image error   : {np.mean(errors):.4f} px")
    print(f"Max  per-image error   : {np.max(errors):.4f} px")
    print(f"\nCamera matrix K:\n{K}")
    print(f"Distortion coefficients: {dist.ravel()}")
    np.savez(CALIB_FILE, K=K, dist=dist, rms=np.float64(rms), img_size=img_size)
    print(f"\nLens calibration saved -> {CALIB_FILE}")


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — surface homography  (pixel → mm on the nail plane)
# ─────────────────────────────────────────────────────────────────────────────

def compute_homography(img, K, dist):
    """
    Given one image of the chessboard lying FLAT on the nail surface,
    compute H that maps undistorted pixel → real-world mm.
    Uses HOMO_CHESSBOARD_SIZE / HOMO_SQUARE_SIZE_MM.

    Returns (H, status_string) or (None, error_string).
    """
    corners, _ = find_corners(img, pattern=HOMO_CHESSBOARD_SIZE)
    if corners is None:
        return None, "Board not detected — check HOMO_CHESSBOARD_SIZE matches your printed board"

    # Remove lens distortion — keep result in pixel scale (P=K)
    und = cv2.undistortPoints(corners, K, dist, P=K).reshape(-1, 2)

    # 2-D world points in mm
    cols, rows = HOMO_CHESSBOARD_SIZE
    world = (np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float32)
             * HOMO_SQUARE_SIZE_MM)

    H, mask = cv2.findHomography(und, world, cv2.RANSAC, 1.0)
    if H is None:
        return None, "findHomography failed"

    inliers = int(mask.ravel().sum())
    return H, f"OK — {inliers}/{len(mask)} inliers"


def mode_homography(image_path=None):
    """
    Compute and save the surface homography.
    Pass an image path, or leave None to capture live from camera index 0.
    """
    K, dist, _ = load_calibration()

    if image_path:
        img = cv2.imread(image_path)
        if img is None:
            print(f"Cannot read: {image_path}")
            sys.exit(1)
        print(f"Using image: {image_path}")
    else:
        # Live capture — works with any OpenCV-compatible camera for this step
        print("Opening camera 0 for live capture.")
        print("  Point camera at the chessboard flat on the nail surface.")
        print("  SPACE = capture  |  ESC = quit\n")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Cannot open camera — pass an image file instead:")
            print("  python Calib.py homography <image>")
            sys.exit(1)
        img = None
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            display = frame.copy()
            corners, _ = find_corners(frame)
            if corners is not None:
                cv2.drawChessboardCorners(display, CHESSBOARD_SIZE, corners, True)
                cv2.putText(display, "Board detected — SPACE to capture",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)
            else:
                cv2.putText(display, "No board — adjust position",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 60, 220), 2)
            cv2.imshow("Homography capture (SPACE=capture, ESC=quit)", _fit(display))
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                cap.release()
                cv2.destroyAllWindows()
                sys.exit(0)
            if key == ord(' ') and corners is not None:
                img = frame.copy()
                break
        cap.release()
        cv2.destroyAllWindows()
        if img is None:
            print("No image captured.")
            sys.exit(1)

    H, msg = compute_homography(img, K, dist)
    print(f"Homography: {msg}")
    if H is None:
        sys.exit(1)

    # Visual check — project world grid back onto the image
    _draw_homography_check(img, H, K, dist)

    np.savez(HOMOGRAPHY_FILE, H=H)
    print(f"Surface homography saved -> {HOMOGRAPHY_FILE}")


def _draw_homography_check(img, H, K, dist):
    """Draw reprojected grid on the image so the user can verify accuracy."""
    H_inv = np.linalg.inv(H)
    cols, rows = HOMO_CHESSBOARD_SIZE
    sq = int(HOMO_SQUARE_SIZE_MM)
    check = img.copy()
    for c in range(0, cols * sq + 1, sq):
        for r in range(0, rows * sq + 1, sq):
            pt_mm = np.array([[[c, r]]], dtype=np.float32)
            pt_px = cv2.perspectiveTransform(pt_mm, H_inv)[0, 0]
            # Re-distort for display on the original (distorted) image
            pt_px_d = cv2.undistortPoints(
                pt_px.reshape(1, 1, 2), K, dist, P=K)[0, 0]
            cv2.circle(check, tuple(pt_px_d.astype(int)), 4, (0, 255, 0), -1)
    cv2.putText(check, "Green dots = reprojected grid (close = good)",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.imshow("Homography check — any key to continue", _fit(check))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────────────────────────────────────
# Public API — used by HikStream.py
# ─────────────────────────────────────────────────────────────────────────────

def load_calibration(calib_path=CALIB_FILE):
    data = np.load(calib_path)
    return data["K"], data["dist"], tuple(data["img_size"])


def load_homography(homo_path=HOMOGRAPHY_FILE):
    return np.load(homo_path)["H"]


def undistort_image(img, K, dist):
    h, w = img.shape[:2]
    new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha=0,
                                               newImgSize=(w, h))
    undist = cv2.undistort(img, K, dist, None, new_K)
    x, y, rw, rh = roi
    if rw > 0 and rh > 0:
        undist = undist[y:y+rh, x:x+rw]
    return undist


def measure_nail_mm(nail, K, dist, H):
    """
    Convert a nail's rotated-rect corners from pixels to real-world mm.

    Returns (width_mm, height_mm, angle_deg, center_mm).
    width >= height  (long axis first, same convention as detect()).
    """
    # 4 corners of the rotated bounding box in pixels
    box_px = cv2.boxPoints(nail['rect']).reshape(-1, 1, 2).astype(np.float32)

    # Remove lens distortion — keep result in pixel scale (P=K)
    box_und = cv2.undistortPoints(box_px, K, dist, P=K)  # (4,1,2)

    # Project through homography to mm
    box_mm = cv2.perspectiveTransform(box_und, H).reshape(-1, 2)

    # Fit a rotated rect in mm space
    rect_mm = cv2.minAreaRect(box_mm)
    (cx, cy), (w, h), angle = rect_mm
    if w < h:
        w, h = h, w
        angle = (angle + 90) if angle < 0 else (angle - 90)
    return float(w), float(h), float(angle), (float(cx), float(cy))


# ─────────────────────────────────────────────────────────────────────────────
# Extra utility modes
# ─────────────────────────────────────────────────────────────────────────────

def mode_preview():
    K, dist, _ = load_calibration()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        sys.exit(1)
    print("Preview — ESC to quit")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        undist = undistort_image(frame, K, dist)
        undist_r = cv2.resize(undist, (frame.shape[1], frame.shape[0]))
        combined = np.hstack([frame, undist_r])
        cv2.putText(combined, "Original",    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(combined, "Undistorted", (frame.shape[1]+10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("Preview (ESC=quit)", _fit(combined))
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyAllWindows()


def mode_undistort(img_path):
    K, dist, _ = load_calibration()
    img = cv2.imread(img_path)
    if img is None:
        print(f"Cannot read: {img_path}")
        sys.exit(1)
    undist = undistort_image(img, K, dist)
    out = str(Path(img_path).parent /
              f"{Path(img_path).stem}_undistorted{Path(img_path).suffix}")
    cv2.imwrite(out, undist)
    print(f"Saved: {out}")
    combined = np.hstack([cv2.resize(img, (640, 480)),
                          cv2.resize(undist, (640, 480))])
    cv2.imshow("Original | Undistorted — any key to close", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def _fit(img, max_w=1280, max_h=720):
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    return cv2.resize(img, None, fx=scale, fy=scale) if scale < 1.0 else img


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = sys.argv[1:]

    if not args:
        # ── Step 1: lens calibration from Calib/ ─────────────────────────────
        calibrate_from_dir(CALIB_DIR)

        # ── Step 2: surface homography from HomoCalib/ (if images exist) ─────
        exts = ("*.bmp", "*.BMP", "*.jpg", "*.JPG", "*.png", "*.PNG")
        homo_imgs = sorted(set(
            p for ext in exts for p in glob.glob(os.path.join(HOMO_DIR, ext))
        ))
        if homo_imgs:
            print(f"\n{'='*60}")
            print(f"HomoCalib/ found — computing surface homography")
            print(f"Using: {os.path.basename(homo_imgs[0])}")
            mode_homography(homo_imgs[0])
        else:
            print(f"\nNo images in '{HOMO_DIR}/' — skipping homography.")
            print(f"To generate homography.npz:")
            print(f"  1. Place chessboard FLAT on the nail surface")
            print(f"  2. Capture one image with HikStream.py (press S)")
            print(f"  3. Copy it into  {HOMO_DIR}/")
            print(f"  4. Run  python Calib.py  again")

    elif args[0] == "homography":
        mode_homography(args[1] if len(args) > 1 else None)
    elif args[0] == "preview":
        mode_preview()
    elif args[0] == "undistort":
        if len(args) < 2:
            print("Usage: python Calib.py undistort <image>")
            sys.exit(1)
        mode_undistort(args[1])
    else:
        calibrate_from_dir(args[0])


if __name__ == "__main__":
    main()
