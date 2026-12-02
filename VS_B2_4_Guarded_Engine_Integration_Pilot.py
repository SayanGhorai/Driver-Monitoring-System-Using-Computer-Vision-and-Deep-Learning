r"""DriverMonitor VS-B2.4 — guarded local video-to-event-engine pilot.

Save beside the previous VS_B2_... scripts in ``drivermonitor_app``.
Run from the parent Driver Monitor VS Code workspace:

  .\drivermonitor_app\.venv\Scripts\python.exe .\drivermonitor_app\VS_B2_4_Guarded_Engine_Integration_Pilot.py --video ".\drivermonitor_app\sample_videos\driver_sample.mp4"

Read-only: reads the trusted Kaggle runtime and an existing video. No downloads,
media writes, changes to models, calibration, thresholds or notebook artifacts.

IMPORTANT: the X-axis 180-degree 3D basis conversion was shown to preserve
reprojection on this particular clip, but this does NOT establish road gaze,
head-angle accuracy or a calibrated camera/driver reference. Attention labels
and events printed here are DIAGNOSTIC PREVIEWS ONLY. Do not use them as alerts.
Phone-use behaviour is not implemented. Yawning in the exported engine uses
an MAR rule; the saved yawn classifier is loaded but not called by this engine.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from VS_B2_Face_Feature_Pilot import ASSET, LEFT_EYE, RIGHT_EYE, MOUTH_OUTER, MODEL_POINTS_3D, ratio
from VS_B2_3_Pose_Basis_Crosscheck import MODEL_TO_CV_BASIS, euler_yaw_pitch_roll

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "kaggle_runtime"


def checked_engine():
    """Verify trusted source/model hashes before loading serialised models."""
    manifest = json.loads((RUNTIME / "runtime_asset_manifest.json").read_text(encoding="utf-8"))
    relevant = {
        "engine.py", "configs/event_policy.json", "models/yawn_model.joblib",
        "models/drowsiness_baseline.joblib", "models/face_landmarker.task",
    }
    entries = {row["relative_path"]: row for row in manifest["assets"]}
    for name in relevant:
        record = entries[name]
        file = RUNTIME / name
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if file.stat().st_size != record["size_bytes"] or digest != record["sha256"]:
            raise RuntimeError(f"Trusted runtime asset failed SHA-256 verification: {name}")
    spec = importlib.util.spec_from_file_location("dm_b24_exported_engine", RUNTIME / "engine.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import the exported inference engine")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_drivermonitor_runtime(bundle_dir=RUNTIME)


def converted_pose(points: np.ndarray, width: int, height: int):
    """Apply verified mathematical 3D model-basis change; NOT calibrated gaze."""
    idx = [1, 152, 33, 263, 61, 291]
    observed = points[idx].astype(np.float64).copy()
    observed[:, 0] *= width
    observed[:, 1] *= height
    K = np.array([[width, 0., width / 2.], [0., width, height / 2.], [0., 0., 1.]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(
        MODEL_POINTS_3D, observed, K, np.zeros((4, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None
    raw_rot, _ = cv2.Rodrigues(rvec)
    converted_rot = raw_rot @ MODEL_TO_CV_BASIS
    raw = euler_yaw_pitch_roll(raw_rot)
    preview = euler_yaw_pitch_roll(converted_rot)
    if not all(math.isfinite(float(v)) for v in (*raw, *preview)):
        return None
    return raw, preview


def main():
    parser = argparse.ArgumentParser(description="Guarded read-only DriverMonitor engine integration pilot")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=90)
    args = parser.parse_args()
    if not 10 <= args.max_frames <= 240:
        parser.error("--max-frames must be between 10 and 240")
    video = args.video.expanduser().resolve()
    if not video.is_file() or not ASSET.is_file():
        raise FileNotFoundError("Input video or trusted MediaPipe model file not found")

    # The driver-facing 10-second sample is an illustrative geometric smoke test.
    # This diagnostic must never be used to claim road-gaze / attention accuracy.
    engine = checked_engine()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    decoded = no_face = invalid_geometry = integrated = 0
    prev_time_ms = -1
    counts = Counter()
    preview_attention = Counter()
    engine_event_counts = Counter()
    raw_pitches = []
    preview_pitches = []
    first_result = None
    last_result = None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("Video FPS invalid")
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ASSET)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as detector:
            while decoded < args.max_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                h, w = bgr.shape[:2]
                t = decoded / fps  # FPS approximation; true PTS handling comes later.
                ms = max(prev_time_ms + 1, round(t * 1000))
                prev_time_ms = ms
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)),
                )
                found = detector.detect_for_video(image, ms)
                decoded += 1
                if not found.face_landmarks or len(found.face_landmarks[0]) <= 400:
                    no_face += 1
                    out = engine.process_frame(t, face_detected=False)
                else:
                    points = np.asarray([(p.x, p.y) for p in found.face_landmarks[0]], dtype=np.float64)
                    pose = converted_pose(points, w, h)
                    if pose is None:
                        invalid_geometry += 1
                        # Fail closed on uncertain geometry. A production adapter
                        # must preserve independent eye analysis separately.
                        continue
                    raw_angles, converted_angles = pose
                    raw_pitches.append(raw_angles[1])
                    preview_pitches.append(converted_angles[1])
                    left_ear = ratio(points, LEFT_EYE)
                    right_ear = ratio(points, RIGHT_EYE)
                    mar = ratio(points, MOUTH_OUTER, mouth=True)
                    eye_valid = math.isfinite(left_ear) or math.isfinite(right_ear)
                    out = engine.process_frame(
                        t, left_ear=left_ear, right_ear=right_ear, mar=mar,
                        yaw_deg=converted_angles[0], pitch_deg=converted_angles[1],
                        face_detected=True, eye_assessable=eye_valid,
                    )
                integrated += 1
                if first_result is None:
                    first_result = out
                last_result = out
                counts[out["drowsiness_status"]] += 1
                preview_attention[out["attention_state"]] += 1
                if out["phone_state"] != "MODEL_UNAVAILABLE":
                    raise AssertionError("Phone-use interface unexpectedly produced a prediction")
    finally:
        cap.release()

    for event in engine.events:
        engine_event_counts[event.get("type", "UNKNOWN")] += 1

    print("=== DriverMonitor VS-B2.4 | GUARDED ENGINE INTEGRATION PILOT ===")
    print("Input:", video.name)
    print("Decoded frames:", decoded)
    print("Integrated frames:", integrated)
    print("No-face frames:", no_face)
    print("Skipped frames with invalid head geometry:", invalid_geometry)
    if raw_pitches:
        print(f"Raw pitch median: {float(np.median(raw_pitches)):+.3f} deg")
        print(f"Basis-converted pitch median (UNCALIBRATED): {float(np.median(preview_pitches)):+.3f} deg")
    print("Drowsiness status counts:", dict(sorted(counts.items())))
    print("Attention PREVIEW counts (not verified gaze):", dict(sorted(preview_attention.items())))
    print("Engine event counts (NOT validated detections):", dict(sorted(engine_event_counts.items())))
    print("Phone-use behaviour: MODEL_UNAVAILABLE (not implemented)")
    print("Yawning: exported engine uses an MAR threshold; saved yawn ML model not invoked")
    print("No calibration, video labels, thresholds, trained models, or source files were changed")
    if decoded == 0 or integrated == 0:
        raise RuntimeError("No frames integrated")
    if decoded / fps < 54 and any(state == "VALID" for state in counts):
        raise AssertionError("Premature drowsiness evaluation on a short video")
    if first_result is None or last_result is None:
        raise RuntimeError("No engine output obtained")
    print("VS-B2.4 ENGINE INPUT/OUTPUT INTEGRATION: PASS (technical smoke test only)")
    print("NEXT GATE: head-angle calibration on manually reviewed directional movements before enabling attention alerts")


if __name__ == "__main__":
    main()
