r"""DriverMonitor VS-B2.1: bounded, read-only MediaPipe facial feature pilot.

Purpose:
  Verify that a local permitted/illustrative video can be decoded, MediaPipe can
  locate a face, and the frozen DM03 geometry definitions can produce EAR/MAR
  and approximate head pose for a few frames. This is NOT a driver-state test.

Save at: drivermonitor_app/VS_B2_Face_Feature_Pilot.py
Run from your 'Driver Monitor' workspace root using the .venv Python:
  .\drivermonitor_app\.venv\Scripts\python.exe .\drivermonitor_app\VS_B2_Face_Feature_Pilot.py --video ".\drivermonitor_app\sample_videos\driver_sample.mp4"

This script does not write files or download anything. It does not load joblib
models, perform network operations, or modify the Kaggle handoff.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

BASE = Path(__file__).resolve().parent
ASSET = BASE / "kaggle_runtime" / "models" / "face_landmarker.task"
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
MOUTH_OUTER = (78, 308, 13, 14, 82, 312)

# Frozen DM03 reference geometry; coordinates arbitrary and not calibrated
# camera measurements. Head pose is ONLY an approximate orientation proxy.
MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0),
], dtype=np.float64)


def ratio(points: np.ndarray, indices: tuple[int, ...], mouth=False) -> float:
    """Reproduce the source DM03 EAR/MAR ratios, with invalid evidence as NaN."""
    try:
        pts = points[list(indices)]
        if mouth:
            v1 = float(np.linalg.norm(pts[2] - pts[3]))
            v2 = float(np.linalg.norm(pts[4] - pts[5]))
        else:
            v1 = float(np.linalg.norm(pts[1] - pts[5]))
            v2 = float(np.linalg.norm(pts[2] - pts[4]))
        h = float(np.linalg.norm(pts[0] - pts[1 if mouth else 3]))
        return (v1 + v2) / (2.0 * h) if h > 1e-9 else math.nan
    except (ValueError, IndexError, FloatingPointError):
        return math.nan


def approximate_head_pose(points: np.ndarray, width: int, height: int) -> tuple[float, float, float]:
    """Reproduce frozen DM03 PnP model. These are not calibrated gaze angles."""
    invalid = (math.nan, math.nan, math.nan)
    try:
        selected = points[[1, 152, 33, 263, 61, 291]].astype(np.float64).copy()
        selected[:, 0] *= width
        selected[:, 1] *= height
        camera = np.array([
            [width, 0.0, width / 2.0],
            [0.0, width, height / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        ok, rvec, _ = cv2.solvePnP(
            MODEL_POINTS_3D, selected, camera, np.zeros((4, 1)),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return invalid
        rot, _ = cv2.Rodrigues(rvec)
        sy = math.hypot(rot[0, 0], rot[1, 0])
        if sy >= 1e-6:
            pitch = math.atan2(rot[2, 1], rot[2, 2])
            yaw = math.atan2(-rot[2, 0], sy)
            roll = math.atan2(rot[1, 0], rot[0, 0])
        else:
            pitch = math.atan2(-rot[1, 2], rot[1, 1])
            yaw = math.atan2(-rot[2, 0], sy)
            roll = 0.0
        result = (math.degrees(yaw), math.degrees(pitch), math.degrees(roll))
        return result if all(math.isfinite(a) for a in result) else invalid
    except (cv2.error, ValueError, IndexError, FloatingPointError):
        return invalid


def summarise_range(label: str, values: list[float]) -> None:
    valid = [v for v in values if math.isfinite(v)]
    if valid:
        print(f"{label}: count={len(valid)}, min={min(valid):.4f}, max={max(valid):.4f}, mean={sum(valid)/len(valid):.4f}")
    else:
        print(f"{label}: UNABLE_TO_ASSESS (0 valid values)")


def main() -> None:
    parser = argparse.ArgumentParser(description="VS-B2.1 read-only face-feature pilot")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=90)
    args = parser.parse_args()
    if args.max_frames < 1 or args.max_frames > 300:
        parser.error("--max-frames must be between 1 and 300")
    video_path = args.video.expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video missing: {video_path}")
    if video_path.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise ValueError("Unsupported video suffix")
    if not ASSET.is_file():
        raise FileNotFoundError(f"Expected trusted Kaggle asset missing: {ASSET}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open the provided video")

    start = time.perf_counter()
    processed = faces = 0
    last_ms = -1
    ear_left: list[float] = []
    ear_right: list[float] = []
    mar_values: list[float] = []
    yaw_values: list[float] = []
    pitch_values: list[float] = []
    errors = 0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("Input video has no usable FPS")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise RuntimeError("Input video has invalid dimensions")

        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ASSET)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as detector:
            while processed < args.max_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
                    raise RuntimeError(f"Invalid decoded frame index {processed}")
                frame_h, frame_w = bgr.shape[:2]
                # Source video FPS is a declared approximation when no precise
                # frame presentation timestamps are provided by the decoder.
                frame_time_s = processed / fps
                stamp_ms = max(last_ms + 1, round(frame_time_s * 1000))
                last_ms = stamp_ms
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                found = detector.detect_for_video(image, stamp_ms)
                if found.face_landmarks:
                    landmarks = found.face_landmarks[0]
                    points = np.asarray([(m.x, m.y) for m in landmarks], dtype=np.float64)
                    if len(points) > 400:
                        faces += 1
                        ear_left.append(ratio(points, LEFT_EYE))
                        ear_right.append(ratio(points, RIGHT_EYE))
                        mar_values.append(ratio(points, MOUTH_OUTER, mouth=True))
                        yaw, pitch, _ = approximate_head_pose(points, frame_w, frame_h)
                        yaw_values.append(yaw)
                        pitch_values.append(pitch)
                    else:
                        errors += 1
                processed += 1
    finally:
        cap.release()

    duration = time.perf_counter() - start
    if processed == 0:
        raise RuntimeError("No frames decoded")
    print("=== DriverMonitor VS-B2.1 | FACE FEATURE PILOT ===")
    print("Input:", video_path.name)
    print("Source:", "ILLUSTRATIVE OR PERMITTED CLIP — not labeled evaluation data")
    print("Frames decoded:", processed)
    print("Frames with 1 selected face:", faces)
    print("Frames without detected usable face:", processed - faces)
    print("Unexpected landmark-length cases:", errors)
    print("Processing wall time (includes model load):", f"{duration:.2f} s")
    print("Video-time covered (approx):", f"{processed/fps:.2f} s")
    summarise_range("LEFT EAR", ear_left)
    summarise_range("RIGHT EAR", ear_right)
    summarise_range("MAR", mar_values)
    summarise_range("Approximate yaw (deg)", yaw_values)
    summarise_range("Approximate pitch (deg)", pitch_values)
    print("No model accuracy, driver safety, or phone-use behaviour inferred.")
    if faces == 0:
        print("RESULT: VIDEO DECODE PASS; FACE FEATURES UNAVAILABLE — a better face-visible clip is needed.")
    else:
        print("VS-B2.1 FACE FEATURE PILOT: PASS (geometry extracted; not ground-truth validation)")


if __name__ == "__main__":
    main()
