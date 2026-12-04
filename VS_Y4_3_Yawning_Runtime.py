"""
DriverMonitor Y4.3 - Portable temporal yawning inference engine.

Reuses the frozen Y3 model and reference implementation.
ML and MAR outputs remain separate experimental candidates.
This module does not diagnose fatigue or driving safety.
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import argparse
import hashlib
import importlib
import json
import math
import sys
import warnings

import joblib
import numpy as np
import sklearn

from sklearn.exceptions import InconsistentVersionWarning


# ------------------------------------------------------------
# 1. Frozen runtime constants
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parent

DEFAULT_RUNTIME = ROOT.parent / "Y3_Runtime_Private"

MODEL_HASH = (
    "6180dafc98286486daf6a16b9d048371580b88141d2a743cc0bed698d2891ed2"
)

CONFIG_HASH = (
    "b48f94d169b39a19c5e2aa1f819aa30eec79641d3f21d1aa2acd13e547e19b49"
)

NUMERICAL_ATOL = 1e-6


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


# ------------------------------------------------------------
# 2. Portable yawning inference engine
# ------------------------------------------------------------

class YawningRuntime:

    def __init__(self, runtime_dir=DEFAULT_RUNTIME):

        self.runtime_dir = Path(runtime_dir).resolve()

        self.reference_dir = (
            self.runtime_dir / "reference_source"
        )

        require(
            self.runtime_dir.is_dir(),
            "Private yawning runtime directory unavailable."
        )

        require(
            sklearn.__version__ == "1.6.1",
            "Unsupported scikit-learn version."
        )

        require(
            np.__version__ == "2.1.3",
            "Unsupported NumPy version."
        )

        require(
            joblib.__version__ == "1.6.0",
            "Unsupported Joblib version."
        )

        manifest = read_json(
            self.runtime_dir
            / "Y3_Runtime_Handoff_Manifest.json"
        )

        self.inventory = {

            item["path"]: item

            for item in manifest["inventory"]

        }

        self.spec = read_json(

            self.verified_file(
                "config/Y3_Runtime_Spec.json"
            )

        )

        frozen_path = self.verified_file(

            "evidence/Y3_Yawning_Frozen_Config.json"

        )

        require(
            sha256(frozen_path) == CONFIG_HASH,
            "Frozen configuration integrity failure."
        )

        frozen = read_json(frozen_path)

        self.model_policy = self.spec["model"]

        self.baseline_policy = self.spec["baseline"]

        self.feature_config = (
            self.spec["feature_configuration"]
        )

        self.base_names = tuple(

            self.feature_config["base_feature_names"]

        )

        self.temporal_names = tuple(

            self.feature_config["temporal_feature_names"]

        )

        require(
            len(self.base_names) == 6,
            "Unexpected base feature count."
        )

        require(
            len(self.temporal_names) == 41,
            "Unexpected temporal feature count."
        )

        require(
            self.feature_config["sampling_fps"] == 15.0,
            "Unexpected sampling configuration."
        )

        require(
            self.model_policy["name"] == "LR_COMBINED",
            "Unexpected yawning model."
        )

        require(
            self.model_policy["score_threshold"] == 0.90,
            "ML threshold changed."
        )

        require(
            self.model_policy["minimum_sustained_duration_s"] == 1.0,
            "ML duration changed."
        )

        require(
            self.baseline_policy["threshold"] == 0.25,
            "MAR threshold changed."
        )

        require(
            self.baseline_policy["minimum_sustained_duration_s"] == 1.5,
            "MAR duration changed."
        )

        require(
            not self.spec["deployment_approved"],
            "Unexpected deployment approval."
        )

        # Verify the exact reference implementations.

        required_modules = [

            "Y3_Temporal_Feature_Builder",

            "Y3_Yawning_Event_Validation"

        ]

        for name in required_modules:

            filename = name + ".py"

            path = self.verified_file(

                "reference_source/" + filename

            )

            require(

                sha256(path)

                == frozen["implementation_artifacts"][filename]["sha256"],

                f"Reference implementation changed: {filename}"

            )

        # Load reference modules from their verified directory.

        sys.path.insert(0, str(self.reference_dir))

        try:

            builder = self.load_reference(
                "Y3_Temporal_Feature_Builder"
            )

            events = self.load_reference(
                "Y3_Yawning_Event_Validation"
            )

        finally:

            sys.path.remove(
                str(self.reference_dir)
            )

        self.build_features = (
            builder.build_temporal_features
        )

        self.detect_events = events.detect_events

        require(

            tuple(builder.TEMPORAL_FEATURE_NAMES)
            == self.temporal_names,

            "Frozen feature ordering mismatch."

        )

        self.mar_index = (
            self.temporal_names.index("current_mar")
        )

        # Load only the trusted model.

        self.model_path = self.verified_file(
            "models/LR_COMBINED.joblib"
        )

        require(

            sha256(self.model_path) == MODEL_HASH,

            "Trained model integrity failure."

        )

        with warnings.catch_warnings():

            warnings.simplefilter(

                "error",

                InconsistentVersionWarning

            )

            self.model = joblib.load(self.model_path)

        require(
            self.model.n_features_in_ == 41,
            "Model input dimension mismatch."
        )

        require(

            self.model.classes_.tolist() == [0, 1],

            "Unexpected model classes."

        )

        self.positive_column = (
            self.model.classes_.tolist().index(1)
        )


    # --------------------------------------------------------
    # 3. Verified private artifact access
    # --------------------------------------------------------

    def verified_file(self, relative_path):

        path = (
            self.runtime_dir / relative_path
        ).resolve()

        require(

            path.is_relative_to(self.runtime_dir),

            "Runtime path escaped private directory."

        )

        require(
            path.is_file(),
            f"Required runtime file missing: {path}"
        )

        require(

            relative_path in self.inventory,

            f"Unregistered runtime file: {relative_path}"

        )

        expected = self.inventory[relative_path]

        require(

            path.stat().st_size == expected["size_bytes"],

            f"Runtime file size mismatch: {relative_path}"

        )

        require(

            sha256(path) == expected["sha256"],

            f"Runtime file hash mismatch: {relative_path}"

        )

        return path


    def load_reference(self, module_name):

        expected = (

            self.reference_dir

            / (module_name + ".py")

        ).resolve()

        cached = sys.modules.get(module_name)

        if cached is not None:

            require(

                Path(cached.__file__).resolve() == expected,

                f"Conflicting cached module: {module_name}"

            )

        module = importlib.import_module(module_name)

        require(

            Path(module.__file__).resolve() == expected,

            f"Unexpected module source: {module_name}"

        )

        return module


    # --------------------------------------------------------
    # 4. Input validation
    # --------------------------------------------------------

    def prepare_inputs(
        self,
        raw_features,
        timestamps_s,
        geometry_valid
    ):

        raw = np.asarray(

            raw_features,

            dtype=np.float32

        ).copy()

        timestamps = np.asarray(

            timestamps_s,

            dtype=np.float64

        ).copy()

        valid = np.asarray(geometry_valid)

        if raw.ndim != 2 or raw.shape[1] != 6:

            raise ValueError(
                "Expected mouth geometry shape (N, 6)."
            )

        count = len(raw)

        if timestamps.shape != (count,):

            raise ValueError(
                "Timestamp count does not match geometry."
            )

        if valid.shape != (count,):

            raise ValueError(
                "Geometry validity count does not match."
            )

        if valid.dtype.kind != "b":

            raise ValueError(
                "Geometry validity must be a Boolean mask."
            )

        valid = valid.copy()

        if not np.isfinite(timestamps).all():

            raise ValueError(
                "Timestamps must be finite."
            )

        if np.any(timestamps < 0):

            raise ValueError(
                "Negative timestamps are not permitted."
            )

        if np.any(np.diff(timestamps) <= 0):

            raise ValueError(
                "Timestamps must be strictly increasing."
            )

        if not np.isfinite(raw[valid]).all():

            raise ValueError(
                "Valid geometry contains nonfinite values."
            )

        # Invalid observations must never act as
        # confident negative yawning evidence.

        raw[~valid] = np.nan

        return raw, timestamps, valid


    # --------------------------------------------------------
    # 5. Main numerical inference API
    # --------------------------------------------------------

    def analyze_geometry(

        self,

        raw_features,

        timestamps_s,

        geometry_valid

    ):

        raw, timestamps, valid = self.prepare_inputs(

            raw_features,

            timestamps_s,

            geometry_valid

        )

        count = len(raw)

        # Use the exact frozen causal feature builder.

        if count:

            temporal, temporal_valid = self.build_features(

                raw,

                timestamps,

                valid

            )

        else:

            temporal = np.empty(

                (0, 41),

                dtype=np.float32

            )

            temporal_valid = np.empty(

                0,

                dtype=bool

            )

        require(

            temporal.shape == (count, 41),

            "Unexpected temporal feature shape."

        )

        require(

            temporal_valid.shape == (count,),

            "Unexpected temporal validity shape."

        )

        require(

            temporal_valid.dtype.kind == "b",

            "Unexpected temporal validity dtype."

        )

        require(

            not np.any(temporal_valid & ~valid),

            "Invalid geometry marked temporally valid."

        )

        require(

            np.isfinite(

                temporal[temporal_valid]

            ).all(),

            "Nonfinite valid temporal features."

        )

        # Preserve missing-evidence observations as NaN.

        scores = np.full(

            count,

            np.nan,

            dtype=np.float32

        )

        mar_scores = np.full(

            count,

            np.nan,

            dtype=np.float32

        )

        if temporal_valid.any():

            scores[temporal_valid] = (

                self.model.predict_proba(

                    temporal[temporal_valid]

                )[:, self.positive_column].astype(

                    np.float32

                )

            )

            mar_scores[temporal_valid] = (

                temporal[

                    temporal_valid,

                    self.mar_index

                ]

            )

        require(

            np.isfinite(scores[temporal_valid]).all(),

            "Nonfinite model scores."

        )

        require(

            np.all(

                (scores[temporal_valid] >= 0)

                &

                (scores[temporal_valid] <= 1)

            ),

            "Model scores outside expected range."

        )

        # Use the exact frozen event detection policy.
        # Do not introduce an OR/AND fusion rule.

        if temporal_valid.any():

            ml_events = self.detect_events(

                scores,

                timestamps,

                temporal_valid,

                self.model_policy["score_threshold"],

                self.model_policy[
                    "minimum_sustained_duration_s"
                ]

            )

            baseline_events = self.detect_events(

                mar_scores,

                timestamps,

                temporal_valid,

                self.baseline_policy["threshold"],

                self.baseline_policy[
                    "minimum_sustained_duration_s"
                ]

            )

        else:

            ml_events = []

            baseline_events = []

        valid_count = int(temporal_valid.sum())

        geometry_count = int(valid.sum())

        if valid_count == 0:

            status = "UNASSESSABLE"

        elif valid_count < count:

            status = "PARTIALLY_ASSESSABLE"

        else:

            status = "ASSESSABLE"

        return {

            "status": status,

            "model": "LR_COMBINED",

            "observations": count,

            "valid_geometry_observations":
                geometry_count,

            "valid_temporal_observations":
                valid_count,

            "geometry_coverage": (

                geometry_count / count

                if count else 0.0

            ),

            "temporal_coverage": (

                valid_count / count

                if count else 0.0

            ),

            "timestamps_s": timestamps,

            "temporal_features": temporal,

            "temporal_valid": temporal_valid,

            "ml_scores": scores,

            "mar_scores": mar_scores,

            "ml_events": ml_events,

            "mar_events": baseline_events,

            "scores_calibrated": False,

            "event_fusion_applied": False,

            "fatigue_diagnosis": False,

            "deployment_approved": False

        }


    # --------------------------------------------------------
    # 6. Adapter for extracted video observations
    # --------------------------------------------------------

    def analyze_extracted(self, extracted):

        required = {

            "features",

            "timestamps_s",

            "valid_geometry",

            "feature_names"

        }

        missing = required.difference(extracted)

        if missing:

            raise ValueError(

                f"Missing extraction fields: {sorted(missing)}"

            )

        if tuple(extracted["feature_names"]) != self.base_names:

            raise ValueError(
                "Extracted mouth feature order differs."
            )

        if "face_counts" in extracted:

            face_counts = np.asarray(
                extracted["face_counts"]
            )

            valid = np.asarray(
                extracted["valid_geometry"]
            )

            if face_counts.shape != valid.shape:

                raise ValueError(
                    "Face counts do not match geometry."
                )

            if np.any(valid & (face_counts != 1)):

                raise ValueError(
                    "Valid geometry has ambiguous face evidence."
                )

        return self.analyze_geometry(

            extracted["features"],

            extracted["timestamps_s"],

            extracted["valid_geometry"]

        )


# ------------------------------------------------------------
# 7. Comparison helper for synthetic event fixtures
# ------------------------------------------------------------

def compare_events(actual, expected):

    if isinstance(expected, dict):

        assert isinstance(actual, dict)

        assert set(actual) == set(expected)

        for key in expected:

            compare_events(

                actual[key],

                expected[key]

            )

    elif isinstance(expected, list):

        assert len(actual) == len(expected)

        for a, e in zip(actual, expected):

            compare_events(a, e)

    elif isinstance(expected, bool):

        assert isinstance(actual, (bool, np.bool_))

        assert bool(actual) == expected

    elif isinstance(expected, (float, int)):

        assert math.isclose(

            float(actual),

            float(expected),

            rel_tol=0,

            abs_tol=NUMERICAL_ATOL

        )

    else:

        assert actual == expected


# ------------------------------------------------------------
# 8. New engine smoke test
# ------------------------------------------------------------

def self_test(runtime_dir):

    started = perf_counter()

    print("=" * 75)

    print("Y4.3 - PORTABLE YAWNING INFERENCE ENGINE")

    print("=" * 75)

    print("\n1. INITIALIZE PORTABLE ENGINE")

    engine = YawningRuntime(runtime_dir)

    print("Trusted model loading: PASS")

    print("Frozen temporal configuration: PASS")

    print("Reference implementation loading: PASS")

    print("\n2. EXECUTE NEW INFERENCE API")

    fixture_path = engine.verified_file(

        "tests/Y3_Synthetic_Parity_Fixture.npz"

    )

    event_path = engine.verified_file(

        "tests/Y3_Expected_Events.json"

    )

    expected_events = read_json(event_path)

    with np.load(

        fixture_path,

        allow_pickle=False

    ) as fixture:

        raw = fixture["raw_features"]

        timestamps = fixture["timestamps_s"]

        geometry_valid = fixture["geometry_valid"]

        expected_temporal = fixture[
            "expected_temporal_features"
        ]

        expected_valid = fixture[
            "expected_temporal_valid"
        ]

        expected_scores = fixture[
            "expected_model_scores"
        ]

        # Exercise the new extraction adapter as well
        # as the main numerical inference engine.

        result = engine.analyze_extracted({

            "features": raw,

            "timestamps_s": timestamps,

            "valid_geometry": geometry_valid,

            "feature_names": fixture[
                "base_feature_names"
            ].tolist(),

            "face_counts": geometry_valid.astype(
                np.int32
            )

        })

    print("New extraction adapter: PASS")

    print("New inference API: PASS")

    print("\n3. VERIFY ENGINE OUTPUT")

    np.testing.assert_array_equal(

        result["temporal_valid"],

        expected_valid

    )

    np.testing.assert_allclose(

        result["temporal_features"],

        expected_temporal,

        rtol=0,

        atol=NUMERICAL_ATOL,

        equal_nan=True

    )

    np.testing.assert_allclose(

        result["ml_scores"],

        expected_scores,

        rtol=0,

        atol=NUMERICAL_ATOL,

        equal_nan=True

    )

    compare_events(

        result["ml_events"],

        expected_events["model_events"]

    )

    compare_events(

        result["mar_events"],

        expected_events["baseline_events"]

    )

    assert result["observations"] == 180

    assert result["valid_temporal_observations"] == 133

    assert len(result["ml_events"]) == 2

    assert len(result["mar_events"]) == 1

    assert not result["event_fusion_applied"]

    assert np.isnan(

        result["ml_scores"][~expected_valid]

    ).all()

    assert np.isnan(

        result["mar_scores"][~expected_valid]

    ).all()

    feature_difference = float(

        np.max(

            np.abs(

                result["temporal_features"][expected_valid]

                - expected_temporal[expected_valid]

            )

        )

    )

    score_difference = float(

        np.max(

            np.abs(

                result["ml_scores"][expected_valid]

                - expected_scores[expected_valid]

            )

        )

    )

    print("Observations:", result["observations"])

    print(
        "Valid temporal observations:",
        result["valid_temporal_observations"]
    )

    print("Maximum feature difference:", feature_difference)

    print("Maximum score difference:", score_difference)

    print("ML candidate events:", len(result["ml_events"]))

    print("MAR candidate events:", len(result["mar_events"]))

    print("Missing evidence remains unknown: PASS")

    print("Separate event outputs: PASS")

    print("Kaggle fixture parity through new engine: PASS")


    # --------------------------------------------------------
    # 9. Save implementation verification report
    # --------------------------------------------------------

    report_dir = engine.runtime_dir / "diagnostics"

    report_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    timestamp = datetime.now(timezone.utc)

    report = {

        "stage": "Y4.3",

        "status": "PORTABLE_NUMERICAL_ENGINE_PASS",

        "created_at_utc": timestamp.isoformat(),

        "implementation": Path(__file__).name,

        "implementation_sha256": sha256(__file__),

        "model": "LR_COMBINED",

        "model_sha256": MODEL_HASH,

        "frozen_configuration_sha256": CONFIG_HASH,

        "observations": result["observations"],

        "valid_temporal_observations":
            result["valid_temporal_observations"],

        "maximum_feature_difference":
            feature_difference,

        "maximum_score_difference":
            score_difference,

        "ml_candidate_events":
            len(result["ml_events"]),

        "mar_candidate_events":
            len(result["mar_events"]),

        "missing_evidence_test": True,

        "synthetic_parity": True,

        "event_fusion_applied": False,

        "model_retrained": False,

        "thresholds_changed": False,

        "vision_runtime_verified": False,

        "real_video_test_completed": False,

        "application_integration_complete": False,

        "deployment_approved": False,

        "execution_duration_seconds": round(

            perf_counter() - started,

            3

        )

    }

    report_path = report_dir / (

        "Y4_3_Portable_Engine_Report_"

        + timestamp.strftime("%Y%m%d_%H%M%S_%f")

        + ".json"

    )

    with report_path.open(

        "x",

        encoding="utf-8"

    ) as f:

        json.dump(

            report,

            f,

            indent=2,

            allow_nan=False

        )

    assert read_json(report_path) == report

    require(

        sha256(engine.model_path) == MODEL_HASH,

        "Original model integrity changed."

    )


    # --------------------------------------------------------
    # 10. Final status
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("Y4.3 - PORTABLE INFERENCE ENGINE COMPLETE")

    print("=" * 75)

    print("Reusable yawning runtime: IMPLEMENTED")

    print("Geometry input validation: IMPLEMENTED")

    print("Video extraction adapter: IMPLEMENTED")

    print("Frozen causal temporal features: PASS")

    print("Trained model inference: PASS")

    print("Separate MAR evidence: PASS")

    print("ML event parity: PASS")

    print("MAR event parity: PASS")

    print("Synthetic integration smoke test: PASS")

    print("Existing model modified: NO")

    print("Model retraining performed: NO")

    print("Frozen thresholds changed: NO")

    print("Additional packages installed: NO")

    print("Existing application modified: NO")

    print("Phone detection modified: NO")

    print("Drowsiness detection modified: NO")

    print("MediaPipe compatibility: PENDING")

    print("Extended temporal edge-case tests: PENDING")

    print("Real-video evaluation: PENDING")

    print("Application integration: PENDING")

    print("Deployment approved: NO")

    print("\nImplementation:", Path(__file__))

    print("Implementation SHA256:", sha256(__file__))

    print("Saved report:", report_path)

    print(

        "Execution duration:",

        round(perf_counter() - started, 3),

        "seconds"

    )

    print("\nY4.3: PASS")

    print("=" * 75)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--self-test",

        action="store_true"

    )

    parser.add_argument(

        "--runtime-dir",

        type=Path,

        default=DEFAULT_RUNTIME

    )

    args = parser.parse_args()

    if not args.self_test:

        parser.error(
            "Specify --self-test."
        )

    self_test(args.runtime_dir)