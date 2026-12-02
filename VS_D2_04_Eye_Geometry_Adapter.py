"""Kaggle-compatible eye geometry adapter for DriverMonitor."""

from pathlib import Path
from collections import Counter
import hashlib
import json
import math

import cv2
import numpy as np

from VS_D2_02_Drowsiness_Runtime import DrowsinessRuntime


ROOT = Path(__file__).resolve().parent

CONFIG_PATH = (
    ROOT / "Kaggle dataset"
    / "DriverMonitor_D2_Drowsiness_Final_Handoff"
    / "D2_Drowsiness_Runtime_Config.json"
)

MODEL_PATH = (
    ROOT / "kaggle_runtime"
    / "models"
    / "face_landmarker.task"
)


class EyeGeometryAdapter:

    def __init__(self, config):

        geometry = config["eye_geometry"]

        self.left_eye = geometry["left_eye_indices"]

        self.right_eye = geometry["right_eye_indices"]

        self.feature_names = geometry["feature_names"]

        assert self.feature_names == [
            "left_ear",
            "right_ear",
            "mean_ear",
            "ear_difference"
        ]

        assert geometry["coordinate_system"] == (
            "IMAGE_PIXEL_COORDINATES"
        )

    @staticmethod
    def calculate_ear(points):

        horizontal = np.linalg.norm(
            points[0] - points[3]
        )

        if horizontal <= 1e-6:
            return np.nan

        vertical_1 = np.linalg.norm(
            points[1] - points[5]
        )

        vertical_2 = np.linalg.norm(
            points[2] - points[4]
        )

        return float(
            (vertical_1 + vertical_2)
            / (2.0 * horizontal)
        )

    def extract(self, faces, width, height):

        result = {
            "geometry_valid": False,
            "face_count": len(faces),
            "mean_ear": None,
            "features": None,
            "eye_visibility_ok": None
        }

        if len(faces) != 1:
            return result

        points = np.array([
            [lm.x * width, lm.y * height]
            for lm in faces[0]
        ], dtype=np.float32)

        indices = self.left_eye + self.right_eye

        if len(points) <= max(indices):
            return result

        if not np.isfinite(points[indices]).all():
            return result

        left = self.calculate_ear(
            points[self.left_eye]
        )

        right = self.calculate_ear(
            points[self.right_eye]
        )

        values = np.array([
            left,
            right,
            (left + right) / 2,
            abs(left - right)
        ], dtype=np.float32)

        if not np.isfinite(values).all():
            return result

        result.update({
            "geometry_valid": True,
            "mean_ear": float(values[2]),
            "features": values.tolist()
        })

        return result


def pilot():

    import mediapipe as mp

    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    print("\n2. MODEL AND RUNTIME COMPATIBILITY")

    config = json.loads(
        CONFIG_PATH.read_text(encoding="utf-8-sig")
    )

    assert MODEL_PATH.is_file(), MODEL_PATH

    model_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    assert model_hash == (
        config["face_landmarker"]["sha256"]
    ), "Local Face Landmarker differs from Kaggle model."

    print("Face Landmarker SHA256: PASS")
    print("MediaPipe:", mp.__version__)
    print("OpenCV:", cv2.__version__)
    print("NumPy:", np.__version__)

    adapter = EyeGeometryAdapter(config)

    synthetic_eye = np.array([
        [0, 1], [1, 0], [3, 0],
        [4, 1], [3, 2], [1, 2]
    ], dtype=np.float32)

    assert np.isclose(
        adapter.calculate_ear(synthetic_eye), 0.5
    )

    assert not adapter.extract(
        [], 1280, 720
    )["geometry_valid"]

    print("EAR geometry test: PASS")
    print("Missing face test: PASS")

    # Locate one previously available local test video.

    dataset_root = ROOT.parent / "Dataset"

    candidates = []

    for name in [
        "driver_sample.mp4",
        "driver_no_phone_compatible.mp4",
        "driver_no_phone.avi",
        "head_turn_review.mp4"
    ]:

        for base in [dataset_root, ROOT]:

            if base.is_dir():
                candidates.extend(base.rglob(name))

        if candidates:
            break

    assert candidates, (
        "No existing driver test video found."
    )

    video_path = sorted(set(candidates))[0]

    print("\n3. REAL VIDEO COMPATIBILITY PILOT")

    print("Video:", video_path)

    settings = config["face_landmarker"]

    options = vision.FaceLandmarkerOptions(

        base_options=mp_tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),

        running_mode=vision.RunningMode.VIDEO,

        num_faces=settings["num_faces"],

        min_face_detection_confidence=settings[
            "min_face_detection_confidence"
        ],

        min_face_presence_confidence=settings[
            "min_face_presence_confidence"
        ],

        min_tracking_confidence=settings[
            "min_tracking_confidence"
        ],

        output_face_blendshapes=False,

        output_facial_transformation_matrixes=False
    )

    engine = DrowsinessRuntime(config)

    cap = cv2.VideoCapture(str(video_path))

    counts = Counter()
    ears = []
    processed = 0

    previous_timestamp_ms = -1

    try:

        assert cap.isOpened()

        fps = float(cap.get(cv2.CAP_PROP_FPS))

        assert math.isfinite(fps) and fps > 0

        print("Video FPS:", fps)

        with vision.FaceLandmarker.create_from_options(
            options
        ) as detector:

            while processed < 120:

                ok, frame = cap.read()

                if not ok:
                    break

                height, width = frame.shape[:2]

                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                timestamp_s = processed / fps

                timestamp_ms = max(
                    previous_timestamp_ms + 1,
                    round(timestamp_s * 1000)
                )

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(rgb)
                )

                prediction = detector.detect_for_video(
                    image, timestamp_ms
                )

                geometry = adapter.extract(
                    prediction.face_landmarks,
                    width,
                    height
                )

                output = engine.update(

                    timestamp_s,

                    geometry["mean_ear"],

                    geometry_valid=geometry[
                        "geometry_valid"
                    ],

                    face_count=geometry["face_count"],

                    eye_visibility_ok=geometry[
                        "eye_visibility_ok"
                    ]
                )

                counts[output["eye_state"]] += 1

                counts["geometry_valid"] += int(
                    geometry["geometry_valid"]
                )

                if geometry["geometry_valid"]:

                    ears.append(
                        geometry["mean_ear"]
                    )

                else:

                    assert output["eye_state"] == "UNKNOWN"

                assert output["safety_assessment"] is False

                previous_timestamp_ms = timestamp_ms

                processed += 1

    finally:

        cap.release()

    assert processed > 0

    assert ears, (
        "No valid facial geometry obtained from pilot."
    )

    report = {

        "stage": "VS-D2-04",

        "video": video_path.name,

        "frames_processed": processed,

        "video_fps": fps,

        "valid_geometry_frames": len(ears),

        "geometry_coverage_pct": (
            len(ears) / processed * 100
        ),

        "eye_state_counts": {
            state: counts[state]
            for state in ["OPEN", "CLOSED", "UNKNOWN"]
        },

        "ear_min": float(min(ears)),

        "ear_max": float(max(ears)),

        "ear_median": float(np.median(ears)),

        "model_sha256": model_hash,

        "mediapipe_version": mp.__version__,

        "threshold": engine.threshold,

        "eye_visibility_independently_verified": False,

        "prediction_accuracy_verified": False,

        "existing_application_modified": False
    }

    output_path = (
        ROOT / "diagnostics"
        / "VS_D2_04_Eye_Geometry_Pilot.json"
    )

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n4. PILOT RESULTS")

    print(json.dumps(report, indent=2))

    print("\nReal video inference: PASS")

    print("Report:", output_path)


if __name__ == "__main__":

    pilot()
