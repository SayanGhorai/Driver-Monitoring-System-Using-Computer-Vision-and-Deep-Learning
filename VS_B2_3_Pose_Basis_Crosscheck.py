r"""DriverMonitor VS-B2.3 — read-only PnP model-to-camera basis cross-check.

Run from the VS Code project root:
  .\drivermonitor_app\.venv\Scripts\python.exe .\drivermonitor_app\VS_B2_3_Pose_Basis_Crosscheck.py --video ".\drivermonitor_app\sample_videos\driver_sample.mp4"

Safe behavior:
  * Reads an existing video and the saved MediaPipe asset; writes nothing.
  * Never loads joblib files or downloads network content.
  * Does not edit or patch the frozen Kaggle engine or its thresholds.
  * Does not interpret camera-centered orientation as verified road gaze.

Why compare coordinate frames?
  The frozen DM03 3D face model uses Y-up, while OpenCV's image coordinates
  have Y-down. A 180-degree rotation around the face-model X axis maps the
  model's positive Y and Z directions to the camera convention. The resulting
  rotated 3D object points and pose matrix must yield identical 2D projected
  image points if the transformation is internally consistent.

This verifies mathematical consistency ONLY. It does not establish that an
uncalibrated camera corresponds to the road-forward direction, nor that the
PnP approximation is accurate against measured head-angle ground truth.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import median

import cv2
import mediapipe as mp
import numpy as np

from VS_B2_Face_Feature_Pilot import ASSET, MODEL_POINTS_3D, approximate_head_pose

# Proper 180-degree rotation about the canonical face X axis. det(B) = +1.
# Never replace this with a standalone pitch adjustment in production.
MODEL_TO_CV_BASIS = np.diag([1.0, -1.0, -1.0]).astype(np.float64)
SELECTED_IDXS = (1, 152, 33, 263, 61, 291)


def euler_yaw_pitch_roll(rotation: np.ndarray) -> tuple[float, float, float]:
    """Use exactly the Euler extraction convention in frozen DM03."""
    sy = math.hypot(float(rotation[0, 0]), float(rotation[1, 0]))
    if sy >= 1e-6:
        pitch = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
        yaw = math.atan2(float(-rotation[2, 0]), sy)
        roll = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    else:
        pitch = math.atan2(float(-rotation[1, 2]), float(rotation[1, 1]))
        yaw = math.atan2(float(-rotation[2, 0]), sy)
        roll = 0.0
    return tuple(map(math.degrees, (yaw, pitch, roll)))


def wrap180(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def circular_difference(a: float, b: float) -> float:
    return abs(wrap180(a - b))


def summary(label: str, values: list[float], unit: str = "deg") -> None:
    if values:
        print(f"{label}: min={min(values):.3f}, median={median(values):.3f}, max={max(values):.3f} {unit}")
    else:
        print(f"{label}: no usable values")


def main() -> None:
    p = argparse.ArgumentParser(description="Read-only PnP model-frame cross-check")
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--max-frames", type=int, default=90)
    args = p.parse_args()
    if not 5 <= args.max_frames <= 300:
        p.error("--max-frames must be between 5 and 300")
    video = args.video.expanduser().resolve()
    if not video.is_file() or not ASSET.is_file():
        raise SystemExit(f"Missing video or FaceLandmarker model: video={video.is_file()}, model={ASSET.is_file()}")

    assert np.allclose(MODEL_TO_CV_BASIS @ MODEL_TO_CV_BASIS, np.eye(3))
    assert np.isclose(np.linalg.det(MODEL_TO_CV_BASIS), 1.0)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit("OpenCV cannot open input")
    frames = usable = 0
    last_timestamp = -1
    raw_pitches: list[float] = []
    corrected_pitches: list[float] = []
    raw_yaws: list[float] = []
    corrected_yaws: list[float] = []
    reproj_rmses: list[float] = []
    equivalent_projection_maxes: list[float] = []
    ref_diff_max = 0.0

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("Invalid source FPS")
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ASSET)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as detector:
            while frames < args.max_frames:
                success, bgr = cap.read()
                if not success:
                    break
                h, w = bgr.shape[:2]
                if h < 1 or w < 1:
                    raise RuntimeError("Invalid source frame dimensions")
                time_ms = max(last_timestamp + 1, round(frames * 1000.0 / fps))
                last_timestamp = time_ms
                rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect_for_video(image, time_ms)
                if result.face_landmarks and len(result.face_landmarks[0]) > max(SELECTED_IDXS):
                    points = np.array([(p.x, p.y) for p in result.face_landmarks[0]], dtype=np.float64)
                    observed = points[list(SELECTED_IDXS)].copy()
                    observed[:, 0] *= w
                    observed[:, 1] *= h
                    K = np.array([[w, 0., w/2.], [0., w, h/2.], [0., 0., 1.]], dtype=np.float64)
                    distortion = np.zeros((4, 1), dtype=np.float64)
                    ok, rvec, tvec = cv2.solvePnP(
                        MODEL_POINTS_3D, observed, K, distortion,
                        flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                    if ok:
                        raw_rot, _ = cv2.Rodrigues(rvec)
                        converted_rot = raw_rot @ MODEL_TO_CV_BASIS
                        raw = euler_yaw_pitch_roll(raw_rot)
                        converted = euler_yaw_pitch_roll(converted_rot)
                        reference = approximate_head_pose(points, w, h)
                        # Mathematical equivalence: new frame points and converted
                        # rotation should project to the same image locations.
                        converted_object = (MODEL_TO_CV_BASIS @ MODEL_POINTS_3D.T).T
                        converted_rvec, _ = cv2.Rodrigues(converted_rot)
                        proj1, _ = cv2.projectPoints(MODEL_POINTS_3D, rvec, tvec, K, distortion)
                        proj2, _ = cv2.projectPoints(converted_object, converted_rvec, tvec, K, distortion)
                        proj1 = proj1.reshape(-1, 2)
                        proj2 = proj2.reshape(-1, 2)
                        if all(math.isfinite(v) for v in (*raw, *converted)):
                            usable += 1
                            raw_yaws.append(raw[0])
                            corrected_yaws.append(converted[0])
                            raw_pitches.append(raw[1])
                            corrected_pitches.append(converted[1])
                            reproj_rmses.append(float(np.sqrt(np.mean(np.sum((proj1 - observed)**2, axis=1)))))
                            equivalent_projection_maxes.append(float(np.max(np.linalg.norm(proj1 - proj2, axis=1))))
                            if all(math.isfinite(v) for v in reference):
                                ref_diff_max = max(ref_diff_max, *(circular_difference(a, b) for a, b in zip(raw, reference)))
                frames += 1
    finally:
        cap.release()

    print("=== DriverMonitor VS-B2.3 | PnP COORDINATE-BASIS CROSS-CHECK ===")
    print("Input:", video.name)
    print(f"Frames decoded: {frames}; frames with usable PnP: {usable}")
    print("Model basis conversion: right-handed X-axis half-turn, diag(1,-1,-1)")
    print("Determinant of basis:", float(np.linalg.det(MODEL_TO_CV_BASIS)))
    summary("Raw pitch", raw_pitches)
    summary("Basis-converted pitch", corrected_pitches)
    summary("Raw yaw", raw_yaws)
    summary("Basis-converted yaw", corrected_yaws)
    summary("Original PnP 2D reprojection RMS", reproj_rmses, "px")
    summary("Max original-vs-converted 2D projection difference", equivalent_projection_maxes, "px")
    print(f"Maximum Euler mismatch with unchanged DM03 implementation: {ref_diff_max:.9f} deg")
    if usable == 0:
        print("RESULT: NO USABLE HEAD POSE. Attention alerts must remain disabled.")
    elif max(equivalent_projection_maxes) > 0.001 or ref_diff_max > 0.001:
        print("RESULT: CROSS-CHECK FAILED. Do not enable the candidate correction.")
    else:
        print("BASIS EQUIVALENCE: PASS (same 2D projection after model-coordinate change)")
        print("LIMITATION: geometric consistency is NOT calibration or verified road gaze.")
    print("The frozen Kaggle engine, original video, model, and thresholds were NOT changed.")
    print("VS-B2.3 COORDINATE-BASIS TEST COMPLETE")


if __name__ == "__main__":
    main()
