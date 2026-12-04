"""
DriverMonitor Y4.4 - Extended yawning runtime tests.

Tests synthetic temporal evidence, missing observations,
causality, malformed inputs and independent analysis calls.

No real-video accuracy or driving-safety claims.
"""

from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import hashlib
import json
import sys
import unittest

import numpy as np

from VS_Y4_3_Yawning_Runtime import (
    YawningRuntime,
    DEFAULT_RUNTIME,
    compare_events
)

ROOT = Path(__file__).resolve().parent

ENGINE_PATH = ROOT / "VS_Y4_3_Yawning_Runtime.py"

EXPECTED_ENGINE_HASH = (
    "19fc7101f0b7efefd56c66f44dab40b343509085128961c8dcbc3da6144a5669"
)

ATOL = 1e-6

FPS = 15.0


def sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


# ------------------------------------------------------------
# 1. Extended runtime test suite
# ------------------------------------------------------------

class YawningRuntimeTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.engine = YawningRuntime(DEFAULT_RUNTIME)

        fixture_path = cls.engine.verified_file(
            "tests/Y3_Synthetic_Parity_Fixture.npz"
        )

        with np.load(
            fixture_path,
            allow_pickle=False
        ) as fixture:

            cls.raw = fixture["raw_features"].copy()

            cls.timestamps = fixture["timestamps_s"].copy()

            cls.valid = fixture["geometry_valid"].copy()

        cls.expected_events = json.loads(
            cls.engine.verified_file(
                "tests/Y3_Expected_Events.json"
            ).read_text(encoding="utf-8")
        )


    def analyze(self, raw=None, timestamps=None, valid=None):

        return self.engine.analyze_geometry(

            self.raw.copy() if raw is None else raw,

            self.timestamps.copy()
            if timestamps is None else timestamps,

            self.valid.copy() if valid is None else valid

        )


    def extraction_payload(self):

        return {

            "features": self.raw.copy(),

            "timestamps_s": self.timestamps.copy(),

            "valid_geometry": self.valid.copy(),

            "feature_names": list(self.engine.base_names),

            "face_counts": self.valid.astype(np.int32)

        }


    def assert_unassessable(self, result):

        self.assertEqual(
            result["status"],
            "UNASSESSABLE"
        )

        self.assertEqual(
            result["valid_temporal_observations"],
            0
        )

        self.assertEqual(result["ml_events"], [])
        self.assertEqual(result["mar_events"], [])

        self.assertTrue(
            np.isnan(result["ml_scores"]).all()
        )

        self.assertTrue(
            np.isnan(result["mar_scores"]).all()
        )


    def run_policy(
        self,
        scores,
        timestamps,
        valid,
        threshold=0.90,
        minimum_duration=1.0
    ):

        return self.engine.detect_events(

            np.asarray(scores, dtype=np.float32),

            np.asarray(timestamps, dtype=np.float64),

            np.asarray(valid, dtype=bool),

            threshold,

            minimum_duration

        )


    # --------------------------------------------------------
    # 2. Missing and insufficient observations
    # --------------------------------------------------------

    def test_01_empty_input_is_unassessable(self):

        result = self.analyze(

            np.empty((0, 6), dtype=np.float32),

            np.empty(0, dtype=np.float64),

            np.empty(0, dtype=bool)

        )

        self.assert_unassessable(result)

        self.assertEqual(
            result["temporal_features"].shape,
            (0, 41)
        )


    def test_02_all_geometry_missing(self):

        result = self.analyze(

            self.raw.copy(),

            self.timestamps.copy(),

            np.zeros(len(self.raw), dtype=bool)

        )

        self.assert_unassessable(result)

        self.assertEqual(
            result["geometry_coverage"],
            0.0
        )


    def test_03_insufficient_temporal_history(self):

        result = self.analyze(

            self.raw[:1].copy(),

            self.timestamps[:1].copy(),

            self.valid[:1].copy()

        )

        self.assert_unassessable(result)


    def test_04_invalid_geometry_values_are_ignored(self):

        reference = self.analyze()

        altered = self.raw.copy()

        altered[~self.valid] = 1000.0

        original = altered.copy()

        result = self.analyze(raw=altered)

        np.testing.assert_array_equal(
            result["temporal_valid"],
            reference["temporal_valid"]
        )

        np.testing.assert_allclose(

            result["ml_scores"],

            reference["ml_scores"],

            rtol=0,

            atol=ATOL,

            equal_nan=True

        )

        # The caller's input must remain unchanged.

        np.testing.assert_array_equal(
            altered,
            original
        )

        self.assertTrue(
            np.isnan(
                result["ml_scores"][~self.valid]
            ).all()
        )


    # --------------------------------------------------------
    # 3. Malformed input rejection
    # --------------------------------------------------------

    def test_05_invalid_input_shapes(self):

        cases = [

            (
                self.raw[:, :5],
                self.timestamps,
                self.valid
            ),

            (
                self.raw,
                self.timestamps[:-1],
                self.valid
            ),

            (
                self.raw,
                self.timestamps,
                self.valid[:-1]
            )

        ]

        for raw, timestamps, valid in cases:

            with self.subTest(
                raw_shape=raw.shape,
                timestamp_shape=timestamps.shape,
                valid_shape=valid.shape
            ):

                with self.assertRaises(ValueError):

                    self.analyze(
                        raw,
                        timestamps,
                        valid
                    )


    def test_06_invalid_timestamps(self):

        cases = []

        duplicate = self.timestamps.copy()
        duplicate[5] = duplicate[4]
        cases.append(("duplicate", duplicate))

        backward = self.timestamps.copy()
        backward[5] = backward[4] - 0.1
        cases.append(("backward", backward))

        negative = self.timestamps.copy()
        negative[0] = -1.0
        cases.append(("negative", negative))

        nonfinite = self.timestamps.copy()
        nonfinite[5] = np.nan
        cases.append(("nan", nonfinite))

        infinite = self.timestamps.copy()
        infinite[5] = np.inf
        cases.append(("infinite", infinite))

        for name, timestamps in cases:

            with self.subTest(case=name):

                with self.assertRaises(ValueError):

                    self.analyze(timestamps=timestamps)


    def test_07_nonboolean_validity_rejected(self):

        with self.assertRaises(ValueError):

            self.analyze(
                valid=self.valid.astype(np.int32)
            )


    def test_08_nonfinite_valid_geometry_rejected(self):

        for value in [np.nan, np.inf, -np.inf]:

            raw = self.raw.copy()
            raw[0, 0] = value

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    self.analyze(raw=raw)


    # --------------------------------------------------------
    # 4. Extraction adapter safeguards
    # --------------------------------------------------------

    def test_09_missing_extraction_fields(self):

        payload = self.extraction_payload()

        del payload["timestamps_s"]

        with self.assertRaises(ValueError):

            self.engine.analyze_extracted(payload)


    def test_10_incorrect_feature_order_rejected(self):

        payload = self.extraction_payload()

        payload["feature_names"] = list(
            reversed(payload["feature_names"])
        )

        with self.assertRaises(ValueError):

            self.engine.analyze_extracted(payload)


    def test_11_ambiguous_face_evidence_rejected(self):

        for face_count in [0, 2, 3]:

            payload = self.extraction_payload()

            payload["face_counts"][0] = face_count

            with self.subTest(face_count=face_count):

                with self.assertRaises(ValueError):

                    self.engine.analyze_extracted(payload)

        payload = self.extraction_payload()

        payload["face_counts"] = (
            payload["face_counts"][:-1]
        )

        with self.assertRaises(ValueError):

            self.engine.analyze_extracted(payload)


    # --------------------------------------------------------
    # 5. Causal features and timestamp continuity
    # --------------------------------------------------------

    def test_12_future_observations_do_not_change_past(self):

        full = self.analyze()

        for end in [40, 80, 100, 140]:

            prefix = self.analyze(

                self.raw[:end].copy(),

                self.timestamps[:end].copy(),

                self.valid[:end].copy()

            )

            with self.subTest(prefix_length=end):

                np.testing.assert_array_equal(

                    prefix["temporal_valid"],

                    full["temporal_valid"][:end]

                )

                np.testing.assert_allclose(

                    prefix["temporal_features"],

                    full["temporal_features"][:end],

                    rtol=0,

                    atol=ATOL,

                    equal_nan=True

                )

                np.testing.assert_allclose(

                    prefix["ml_scores"],

                    full["ml_scores"][:end],

                    rtol=0,

                    atol=ATOL,

                    equal_nan=True

                )


    def test_13_timestamp_gap_resets_temporal_history(self):

        timestamps = self.timestamps.copy()

        # Introduce a discontinuity exceeding
        # the frozen maximum observation gap of 0.20 s.

        timestamps[60:] += 1.0

        result = self.analyze(
            timestamps=timestamps
        )

        self.assertTrue(
            result["temporal_valid"][59]
        )

        self.assertFalse(
            result["temporal_valid"][60]
        )

        self.assertFalse(
            result["temporal_valid"][61]
        )

        self.assertTrue(
            np.isnan(result["ml_scores"][60])
        )

        self.assertTrue(
            np.isnan(result["mar_scores"][60])
        )

        # Temporal inference must recover after
        # sufficient fresh valid observations.

        self.assertTrue(
            result["temporal_valid"][62:95].any()
        )


    # --------------------------------------------------------
    # 6. Temporal event policy tests
    # --------------------------------------------------------

    def test_14_brief_opening_rejected(self):

        timestamps = np.arange(90) / FPS

        valid = np.ones(90, dtype=bool)

        scores = np.zeros(90, dtype=np.float32)

        scores[20:28] = 0.95

        events = self.run_policy(
            scores,
            timestamps,
            valid
        )

        self.assertEqual(events, [])


    def test_15_sustained_opening_confirmed(self):

        timestamps = np.arange(90) / FPS

        valid = np.ones(90, dtype=bool)

        scores = np.zeros(90, dtype=np.float32)

        scores[30:60] = 0.95

        events = self.run_policy(
            scores,
            timestamps,
            valid
        )

        self.assertEqual(len(events), 1)

        self.assertAlmostEqual(
            events[0]["confirmation_s"],
            3.0,
            places=6
        )

        # Compare the separate MAR baseline policy.

        mar = np.zeros(90, dtype=np.float32)

        mar[30:60] = 0.40

        baseline_events = self.run_policy(

            mar,

            timestamps,

            valid,

            threshold=0.25,

            minimum_duration=1.5

        )

        self.assertEqual(
            len(baseline_events),
            1
        )

        self.assertGreaterEqual(

            baseline_events[0]["confirmation_s"],

            3.5 - ATOL

        )


    def test_16_missing_geometry_breaks_event_continuity(self):

        timestamps = np.arange(24) / FPS

        scores = np.full(
            24,
            0.95,
            dtype=np.float32
        )

        valid = np.ones(24, dtype=bool)

        # Each side of the interruption is shorter
        # than the required one-second duration.

        valid[11] = False

        scores[11] = np.nan

        events = self.run_policy(
            scores,
            timestamps,
            valid
        )

        self.assertEqual(events, [])


    def test_17_timestamp_gap_breaks_event_continuity(self):

        timestamps = np.arange(24) / FPS

        timestamps[12:] += 1.0

        scores = np.full(
            24,
            0.95,
            dtype=np.float32
        )

        valid = np.ones(24, dtype=bool)

        events = self.run_policy(
            scores,
            timestamps,
            valid
        )

        self.assertEqual(events, [])


    # --------------------------------------------------------
    # 7. Independent analysis calls
    # --------------------------------------------------------

    def test_18_repeated_calls_do_not_share_temporal_state(self):

        first = self.analyze()

        missing = self.analyze(

            valid=np.zeros(
                len(self.raw),
                dtype=bool
            )

        )

        self.assert_unassessable(missing)

        second = self.analyze()

        np.testing.assert_array_equal(

            first["temporal_valid"],

            second["temporal_valid"]

        )

        np.testing.assert_allclose(

            first["ml_scores"],

            second["ml_scores"],

            rtol=0,

            atol=ATOL,

            equal_nan=True

        )

        compare_events(

            second["ml_events"],

            self.expected_events["model_events"]

        )

        compare_events(

            second["mar_events"],

            self.expected_events["baseline_events"]

        )

        self.assertFalse(
            second["event_fusion_applied"]
        )

        self.assertFalse(
            second["fatigue_diagnosis"]
        )

        self.assertFalse(
            second["deployment_approved"]
        )


# ------------------------------------------------------------
# 8. Execute and save verification evidence
# ------------------------------------------------------------

def main():

    started = perf_counter()

    print("=" * 75)
    print("Y4.4 - EXTENDED YAWNING RUNTIME TESTS")
    print("=" * 75)

    assert sha256(ENGINE_PATH) == EXPECTED_ENGINE_HASH, (
        "Previously verified engine source has changed."
    )

    print("\nVerified Y4.3 implementation: PASS")

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        YawningRuntimeTests
    )

    expected_count = suite.countTestCases()

    assert expected_count == 18

    print("Planned tests:", expected_count)
    print()

    result = unittest.TextTestRunner(

        stream=sys.stdout,

        verbosity=2

    ).run(suite)

    successful = (

        result.wasSuccessful()

        and result.testsRun == expected_count

        and not result.skipped

    )

    assert sha256(ENGINE_PATH) == EXPECTED_ENGINE_HASH

    timestamp = datetime.now(timezone.utc)

    report = {

        "stage": "Y4.4",

        "status": (
            "TEMPORAL_RUNTIME_TESTS_PASS"
            if successful
            else "TEMPORAL_RUNTIME_TESTS_FAILED"
        ),

        "created_at_utc": timestamp.isoformat(),

        "engine_sha256": EXPECTED_ENGINE_HASH,

        "test_source_sha256": sha256(__file__),

        "expected_tests": expected_count,

        "executed_tests": result.testsRun,

        "failures": [

            {
                "test": str(test),
                "traceback": details
            }

            for test, details in result.failures

        ],

        "errors": [

            {
                "test": str(test),
                "traceback": details
            }

            for test, details in result.errors

        ],

        "skipped": len(result.skipped),

        "all_tests_passed": successful,

        "engine_source_modified": False,

        "model_retrained": False,

        "thresholds_changed": False,

        "real_video_validation": False,

        "vision_runtime_verified": False,

        "deployment_approved": False,

        "execution_duration_seconds": round(
            perf_counter() - started,
            3
        )

    }

    report_dir = DEFAULT_RUNTIME / "diagnostics"

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = report_dir / (

        "Y4_4_Temporal_Runtime_Tests_"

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
            allow_nan=False
        )

    assert json.loads(
        report_path.read_text(encoding="utf-8")
    ) == report

    print("\n" + "=" * 75)
    print("Y4.4 - FINAL TEST STATUS")
    print("=" * 75)

    print("Planned tests:", expected_count)
    print("Executed tests:", result.testsRun)
    print("Failures:", len(result.failures))
    print("Errors:", len(result.errors))
    print("Skipped:", len(result.skipped))

    print("Existing engine modified: NO")
    print("Existing application modified: NO")
    print("Phone detection modified: NO")
    print("Drowsiness detection modified: NO")
    print("Model retraining performed: NO")
    print("Frozen thresholds changed: NO")
    print("Additional packages installed: NO")

    print("MediaPipe compatibility: PENDING")
    print("Real-video evaluation: PENDING")
    print("Application integration: PENDING")
    print("Deployment approved: NO")

    print("\nTest source:", Path(__file__))
    print("Saved report:", report_path)

    print(
        "Execution duration:",
        round(perf_counter() - started, 3),
        "seconds"
    )

    if successful:

        print("\nY4.4: PASS")

    else:

        print("\nY4.4: FAIL")

    print("=" * 75)

    return 0 if successful else 1


if __name__ == "__main__":

    raise SystemExit(main())