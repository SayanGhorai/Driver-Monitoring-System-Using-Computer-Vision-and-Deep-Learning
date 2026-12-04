"""
DriverMonitor Y4.5 - Real-video yawning inference.

Uses the frozen Y3 mouth extractor and Y4.3 numerical runtime.
Preserves the existing Face Landmarker and trained model.

Outputs experimental yawning candidates, not fatigue diagnoses
or confirmed driving-safety assessments.
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import argparse
import importlib.metadata
import json
import math
import sys

import numpy as np

from VS_Y4_3_Yawning_Runtime import (
    YawningRuntime,
    DEFAULT_RUNTIME,
    MODEL_HASH,
    sha256
)


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parent

DEFAULT_FACE_MODEL = (
    ROOT / "kaggle_runtime"
    / "models" / "face_landmarker.task"
)

EXPECTED_FACE_HASH = (
    "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
)

EXPECTED_ENGINE_HASH = (
    "19fc7101f0b7efefd56c66f44dab40b343509085128961c8dcbc3da6144a5669"
)

TARGET_FPS = 15.0

ENGINE_PATH = (
    ROOT / "VS_Y4_3_Yawning_Runtime.py"
)


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def json_default(value):

    if isinstance(value, np.generic):

        return value.item()

    if isinstance(value, np.ndarray):

        return value.tolist()

    raise TypeError(
        f"Unsupported JSON value: {type(value)}"
    )


# ------------------------------------------------------------
# 2. Reusable real-video yawning runtime
# ------------------------------------------------------------

class YawningVideoRuntime:

    def __init__(
        self,
        runtime_dir=DEFAULT_RUNTIME,
        face_model=DEFAULT_FACE_MODEL
    ):

        require(

            sha256(ENGINE_PATH) == EXPECTED_ENGINE_HASH,

            "Previously verified Y4.3 engine has changed."

        )

        self.engine = YawningRuntime(runtime_dir)

        self.face_model = Path(face_model).resolve()

        require(

            self.face_model.is_file(),

            f"Face Landmarker not found: {self.face_model}"

        )

        require(

            sha256(self.face_model) == EXPECTED_FACE_HASH,

            "Face Landmarker integrity failure."

        )

        require(

            self.engine.spec["face_landmarker_sha256"]
            == EXPECTED_FACE_HASH,

            "Face Landmarker differs from frozen Y3 configuration."

        )

        frozen_path = self.engine.verified_file(

            "evidence/Y3_Yawning_Frozen_Config.json"

        )

        frozen = json.loads(

            frozen_path.read_text(encoding="utf-8")

        )

        # Reuse the original verified mouth extractor.
        # No landmark formula changes.

        filename = "Y3_Mouth_Feature_Extractor.py"

        self.extractor_path = self.engine.verified_file(

            "reference_source/" + filename

        )

        self.extractor_hash = (

            frozen["implementation_artifacts"]

            [filename]["sha256"]

        )

        require(

            sha256(self.extractor_path)
            == self.extractor_hash,

            "Original mouth extractor integrity failure."

        )

        sys.path.insert(

            0,

            str(self.engine.reference_dir)

        )

        try:

            extractor = self.engine.load_reference(

                "Y3_Mouth_Feature_Extractor"

            )

        finally:

            sys.path.remove(

                str(self.engine.reference_dir)

            )

        require(

            tuple(extractor.FEATURE_NAMES)
            == self.engine.base_names,

            "Mouth geometry feature order mismatch."

        )

        require(

            float(extractor.TARGET_FPS)
            == TARGET_FPS,

            "Original sampling configuration differs."

        )

        self.extract_video = extractor.extract_video

        self.mediapipe_version = (

            importlib.metadata.version("mediapipe")

        )


    # --------------------------------------------------------
    # 3. Extract and analyze actual video
    # --------------------------------------------------------

    def analyze_video(
        self,
        video_path,
        limit_s=None
    ):

        video = Path(video_path).resolve()

        require(

            video.is_file(),

            f"Input video not found: {video}"

        )

        if limit_s is not None:

            if not math.isfinite(limit_s) or limit_s <= 0:

                raise ValueError(
                    "Video limit must be finite and positive."
                )

        print("\nExtracting verified mouth geometry...")

        started = perf_counter()

        extracted = self.extract_video(

            video_path=video,

            model_path=self.face_model,

            target_fps=TARGET_FPS,

            limit_s=limit_s

        )

        extraction_seconds = perf_counter() - started

        required = {

            "features",

            "timestamps_s",

            "source_frame_indices",

            "valid_geometry",

            "face_counts",

            "source_fps",

            "target_fps",

            "frames_decoded",

            "frames_reported",

            "reached_eof",

            "feature_names"

        }

        missing = required.difference(extracted)

        require(

            not missing,

            f"Missing extraction fields: {sorted(missing)}"

        )

        raw = np.asarray(extracted["features"])

        timestamps = np.asarray(

            extracted["timestamps_s"],

            dtype=np.float64

        )

        valid = np.asarray(

            extracted["valid_geometry"]

        )

        face_counts = np.asarray(

            extracted["face_counts"]

        )

        frame_indices = np.asarray(

            extracted["source_frame_indices"]

        )

        count = len(raw)

        require(

            raw.shape == (count, 6),

            "Unexpected extracted mouth geometry shape."

        )

        require(

            count > 0,

            "No video observations were extracted."

        )

        require(

            timestamps.shape == (count,),

            "Timestamp alignment failure."

        )

        require(

            valid.shape == (count,)
            and valid.dtype.kind == "b",

            "Unexpected geometry validity mask."

        )

        require(

            face_counts.shape == (count,),

            "Face count alignment failure."

        )

        require(

            frame_indices.shape == (count,),

            "Source frame alignment failure."

        )

        require(

            np.all(np.diff(frame_indices) > 0),

            "Source frame indices are not increasing."

        )

        require(

            not np.any(valid & (face_counts != 1)),

            "Ambiguous face evidence marked valid."

        )

        require(

            float(extracted["target_fps"]) == TARGET_FPS,

            "Unexpected target sampling rate."

        )

        source_fps = float(extracted["source_fps"])

        require(

            math.isfinite(source_fps) and source_fps > 0,

            "Invalid source FPS."

        )

        print("Video geometry extraction: PASS")

        print("Timestamp and frame alignment: PASS")

        print("Ambiguous face safeguards: PASS")

        # Call the already tested numerical inference API.

        inference_started = perf_counter()

        result = self.engine.analyze_extracted(extracted)

        inference_seconds = (

            perf_counter() - inference_started

        )

        require(

            result["observations"] == count,

            "Inference observation count mismatch."

        )

        require(

            not np.any(

                result["temporal_valid"] & ~valid

            ),

            "Invalid geometry used for model inference."

        )

        require(

            np.isnan(

                result["ml_scores"]

                [~result["temporal_valid"]]

            ).all(),

            "Missing evidence produced a model score."

        )

        require(

            not result["event_fusion_applied"],

            "Unexpected model and baseline fusion."

        )

        quality_flags = []

        if result["geometry_coverage"] < 0.80:

            quality_flags.append(

                "LOW_GEOMETRY_COVERAGE"

            )

        if result["temporal_coverage"] < 0.80:

            quality_flags.append(

                "LOW_TEMPORAL_COVERAGE"

            )

        if source_fps < TARGET_FPS:

            quality_flags.append(

                "SOURCE_FPS_BELOW_TARGET"

            )

        if not bool(extracted["reached_eof"]):

            quality_flags.append(

                "FULL_VIDEO_NOT_PROCESSED"

            )

        if result["valid_temporal_observations"] == 0:

            quality_flags.append(

                "INSUFFICIENT_VALID_TEMPORAL_EVIDENCE"

            )

        # These quality flags are diagnostics only.
        # They do not modify frozen model thresholds.

        return {

            "video_name": video.name,

            "source_fps": source_fps,

            "target_fps": TARGET_FPS,

            "frames_decoded":
                int(extracted["frames_decoded"]),

            "frames_reported":
                int(extracted["frames_reported"]),

            "reached_eof":
                bool(extracted["reached_eof"]),

            "observations": count,

            "source_frame_indices": frame_indices,

            "timestamps_s": timestamps,

            "valid_geometry": valid,

            "face_counts": face_counts,

            "no_face_observations":
                int(np.sum(face_counts == 0)),

            "multiple_face_observations":
                int(np.sum(face_counts > 1)),

            "inference": result,

            "quality_flags": quality_flags,

            "extraction_seconds": extraction_seconds,

            "inference_seconds": inference_seconds

        }


# ------------------------------------------------------------
# 4. Local video integration pilot
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--video",

        type=Path,

        required=True

    )

    parser.add_argument(

        "--runtime-dir",

        type=Path,

        default=DEFAULT_RUNTIME

    )

    parser.add_argument(

        "--face-model",

        type=Path,

        default=DEFAULT_FACE_MODEL

    )

    parser.add_argument(

        "--limit-seconds",

        type=float,

        default=None

    )

    args = parser.parse_args()

    started = perf_counter()

    print("=" * 75)

    print("Y4.5 - REAL VIDEO YAWNING INFERENCE")

    print("=" * 75)

    print("\n1. INITIALIZE VERIFIED VIDEO RUNTIME")

    runtime = YawningVideoRuntime(

        runtime_dir=args.runtime_dir,

        face_model=args.face_model

    )

    print("Existing Y4.3 engine: VERIFIED")

    print("Trained yawning model: VERIFIED")

    print("Original mouth feature extractor: VERIFIED")

    print("Face Landmarker: VERIFIED")

    print("MediaPipe:", runtime.mediapipe_version)

    print("Kaggle MediaPipe version: 0.10.32")

    print("Processing device: CPU")

    print("\n2. PROCESS LOCAL VIDEO")

    print("Video:", args.video)

    print(

        "Processing limit:",

        args.limit_seconds

        if args.limit_seconds is not None

        else "FULL VIDEO"

    )

    output = runtime.analyze_video(

        video_path=args.video,

        limit_s=args.limit_seconds

    )

    result = output["inference"]

    print("\n3. VIDEO PROCESSING RESULTS")

    print("Source FPS:", output["source_fps"])

    print("Target FPS:", output["target_fps"])

    print("Decoded frames:", output["frames_decoded"])

    print("Reported frames:", output["frames_reported"])

    print("Reached video EOF:", output["reached_eof"])

    print("Sampled observations:", output["observations"])

    print(

        "Valid mouth geometry:",

        result["valid_geometry_observations"]

    )

    print(

        "Valid temporal observations:",

        result["valid_temporal_observations"]

    )

    print(

        "Geometry coverage:",

        f'{result["geometry_coverage"] * 100:.2f}%'

    )

    print(

        "Temporal coverage:",

        f'{result["temporal_coverage"] * 100:.2f}%'

    )

    print(

        "Missing-face observations:",

        output["no_face_observations"]

    )

    print(

        "Multiple-face observations:",

        output["multiple_face_observations"]

    )

    print("Analysis status:", result["status"])

    print(

        "Quality flags:",

        output["quality_flags"] or "NONE"

    )

    print("\n4. SEPARATE YAWNING CANDIDATE EVENTS")

    print(

        "ML candidate events:",

        len(result["ml_events"])

    )

    for index, event in enumerate(

        result["ml_events"],

        start=1

    ):

        print(

            f"ML EVENT {index}:",

            json.dumps(

                event,

                default=json_default,

                allow_nan=False

            )

        )

    print(

        "\nMAR candidate events:",

        len(result["mar_events"])

    )

    for index, event in enumerate(

        result["mar_events"],

        start=1

    ):

        print(

            f"MAR EVENT {index}:",

            json.dumps(

                event,

                default=json_default,

                allow_nan=False

            )

        )

    if not result["ml_events"]:

        print(

            "\nNo ML yawning candidates detected."

        )

        print(

            "This does not establish absence of yawning."

        )

    print("Event fusion: DISABLED")

    # --------------------------------------------------------
    # 5. Confirm artifact preservation
    # --------------------------------------------------------

    print("\n5. VERIFY ARTIFACT PRESERVATION")

    require(

        sha256(ENGINE_PATH) == EXPECTED_ENGINE_HASH,

        "Existing yawning runtime changed."

    )

    require(

        sha256(runtime.engine.model_path) == MODEL_HASH,

        "Trained yawning model changed."

    )

    require(

        sha256(runtime.face_model) == EXPECTED_FACE_HASH,

        "Face Landmarker changed."

    )

    require(

        sha256(runtime.extractor_path)
        == runtime.extractor_hash,

        "Original mouth extractor changed."

    )

    print("Existing yawning runtime: PRESERVED")

    print("Trained model: PRESERVED")

    print("Face Landmarker: PRESERVED")

    print("Original feature extractor: PRESERVED")

    # --------------------------------------------------------
    # 6. Save private real-video diagnostics
    # --------------------------------------------------------

    timestamp = datetime.now(timezone.utc)

    valid_inference = (

        result["valid_temporal_observations"] > 0

    )

    full_video = output["reached_eof"]

    pilot_passed = valid_inference and full_video

    report = {

        "stage": "Y4.5",

        "status": (

            "REAL_VIDEO_PIPELINE_PASS"

            if pilot_passed

            else "REAL_VIDEO_PIPELINE_REVIEW_REQUIRED"

        ),

        "created_at_utc": timestamp.isoformat(),

        "implementation_sha256": sha256(__file__),

        "video_name": output["video_name"],

        "model": "LR_COMBINED",

        "model_sha256": MODEL_HASH,

        "face_landmarker_sha256":
            EXPECTED_FACE_HASH,

        "mediapipe_version":
            runtime.mediapipe_version,

        "source_fps": output["source_fps"],

        "target_fps": output["target_fps"],

        "frames_decoded":
            output["frames_decoded"],

        "reached_eof":
            full_video,

        "observations":
            output["observations"],

        "valid_geometry_observations":
            result["valid_geometry_observations"],

        "valid_temporal_observations":
            result["valid_temporal_observations"],

        "geometry_coverage":
            result["geometry_coverage"],

        "temporal_coverage":
            result["temporal_coverage"],

        "analysis_status":
            result["status"],

        "quality_flags":
            output["quality_flags"],

        "ml_events":
            result["ml_events"],

        "mar_events":
            result["mar_events"],

        "vision_runtime_compatible_for_tested_video":
            True,

        "cross_version_landmark_parity_verified":
            False,

        "real_video_inference_completed":
            True,

        "assessable_temporal_evidence":
            valid_inference,

        "ground_truth_available":
            False,

        "accuracy_verified":
            False,

        "driver_identity_verified":
            False,

        "mouth_visibility_verified":
            False,

        "event_fusion_applied":
            False,

        "model_retrained":
            False,

        "thresholds_changed":
            False,

        "raw_video_exported":
            False,

        "application_integration_complete":
            False,

        "deployment_approved":
            False,

        "extraction_seconds":
            round(output["extraction_seconds"], 3),

        "inference_seconds":
            round(output["inference_seconds"], 3),

        "total_execution_seconds":
            round(perf_counter() - started, 3)

    }

    report_dir = (

        runtime.engine.runtime_dir / "diagnostics"

    )

    report_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    report_path = report_dir / (

        "Y4_5_Real_Video_Report_"

        + timestamp.strftime("%Y%m%d_%H%M%S_%f")

        + ".json"

    )

    with report_path.open(

        "x",

        encoding="utf-8"

    ) as handle:

        json.dump(

            report,

            handle,

            indent=2,

            default=json_default,

            allow_nan=False

        )

    print("\n" + "=" * 75)

    print("Y4.5 - FINAL REAL VIDEO STATUS")

    print("=" * 75)

    print("Reusable video runtime: IMPLEMENTED")

    print("Real-video feature extraction: PASS")

    print("MediaPipe compatibility on tested video: PASS")

    print("Trained model inference: EXECUTED")

    print(

        "Assessable temporal evidence:",

        "YES" if valid_inference else "NO"

    )

    print(

        "Full video processed:",

        "YES" if full_video else "NO"

    )

    print("ML and MAR events: SEPARATE")

    print("Existing application modified: NO")

    print("Phone detection modified: NO")

    print("Drowsiness detection modified: NO")

    print("Additional packages installed: NO")

    print("Existing model weights modified: NO")

    print("Frozen thresholds changed: NO")

    print("Model retraining performed: NO")

    print("Raw video exported: NO")

    print("Ground-truth accuracy verified: NO")

    print("Application integration: PENDING")

    print("Deployment approved: NO")

    print(

        "Execution duration:",

        round(perf_counter() - started, 3),

        "seconds"

    )

    print("\nImplementation:", Path(__file__))

    print("Implementation SHA256:", sha256(__file__))

    print("Saved report:", report_path)

    if pilot_passed:

        print("\nY4.5 VIDEO PILOT: PASS")

    else:

        print("\nY4.5 VIDEO PILOT: REVIEW_REQUIRED")

    print("=" * 75)

    return 0 if pilot_passed else 2


if __name__ == "__main__":

    raise SystemExit(main())