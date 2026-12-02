from pathlib import Path
import unittest

from VS_D2_02_Drowsiness_Runtime import DrowsinessRuntime


ROOT = Path(__file__).resolve().parent

CONFIG = (
    ROOT / "Kaggle dataset"
    / "DriverMonitor_D2_Drowsiness_Final_Handoff"
    / "D2_Drowsiness_Runtime_Config.json"
)


class DrowsinessRuntimeTests(unittest.TestCase):

    def setUp(self):

        self.engine = DrowsinessRuntime.from_config(CONFIG)

    def observe(self, t, ear, **kwargs):

        options = {
            "geometry_valid": True,
            "face_count": 1,
            "eye_visibility_ok": True
        }

        options.update(kwargs)

        return self.engine.update(
            t, ear, **options
        )

    def test_01_configuration(self):

        self.assertAlmostEqual(
            self.engine.threshold, 0.135
        )

        self.assertEqual(self.engine.window_s, 60.0)
        self.assertEqual(self.engine.max_gap_s, 0.5)

    def test_02_open_and_closed(self):

        self.assertEqual(
            self.observe(0, 0.25)["eye_state"], "OPEN"
        )

        self.assertEqual(
            self.observe(0.1, 0.135)["eye_state"], "CLOSED"
        )

    def test_03_prolonged_closure(self):

        for i in range(7):

            result = self.observe(i / 10, 0.10)

        self.assertTrue(result["prolonged_closure"])
        self.assertFalse(result["long_closure"])

    def test_04_long_closure(self):

        for i in range(16):

            result = self.observe(i / 10, 0.10)

        self.assertTrue(result["long_closure"])

    def test_05_missing_geometry(self):

        self.observe(0, 0.10)
        self.observe(0.1, 0.10)

        result = self.observe(
            0.2, 0.10,
            geometry_valid=False
        )

        self.assertEqual(result["eye_state"], "UNKNOWN")

        self.assertEqual(
            result["observed_closure_s"], 0
        )

        result = self.observe(0.3, 0.10)

        self.assertFalse(result["prolonged_closure"])

    def test_06_multiple_faces(self):

        result = self.observe(
            0, 0.10, face_count=2
        )

        self.assertEqual(result["eye_state"], "UNKNOWN")

    def test_07_obscured_eyes(self):

        result = self.observe(
            0, 0.10, eye_visibility_ok=False
        )

        self.assertEqual(result["eye_state"], "UNKNOWN")

    def test_08_invalid_ear(self):

        result = self.observe(0, float("nan"))

        self.assertEqual(result["eye_state"], "UNKNOWN")

    def test_09_timestamp_gap(self):

        self.observe(0, 0.10)
        self.observe(0.4, 0.10)

        result = self.observe(1.1, 0.10)

        self.assertEqual(
            result["reset_reason"], "TIMESTAMP_GAP"
        )

        self.assertEqual(
            result["observed_closure_s"], 0
        )

    def test_10_scene_change(self):

        self.observe(0, 0.10)
        self.observe(0.4, 0.10)

        result = self.observe(
            0.5, 0.10, scene_changed=True
        )

        self.assertEqual(
            result["reset_reason"], "SCENE_CHANGE"
        )

        self.assertEqual(
            result["observed_closure_s"], 0
        )

    def test_11_short_video_perclos(self):

        for i in range(81):

            result = self.observe(i / 10, 0.10)

        self.assertIsNone(
            result["closed_eye_fraction_proxy"]
        )

        self.assertEqual(
            result["perclos_status"],
            "INSUFFICIENT_DURATION"
        )

    def test_12_full_window_perclos(self):

        for i in range(601):

            ear = 0.10 if i < 150 else 0.25

            result = self.observe(i / 10, ear)

        self.assertEqual(
            result["perclos_status"], "AVAILABLE"
        )

        self.assertAlmostEqual(
            result["closed_eye_fraction_proxy"],
            0.25,
            places=5
        )

        self.assertTrue(
            result["elevated_closure_fraction"]
        )

    def test_13_insufficient_coverage(self):

        for i in range(601):

            result = self.observe(
                i / 10, 0.25,
                geometry_valid=(i < 200)
            )

        self.assertEqual(
            result["perclos_status"],
            "INSUFFICIENT_COVERAGE"
        )

        self.assertIsNone(
            result["closed_eye_fraction_proxy"]
        )

    def test_14_experimental_blink(self):

        self.observe(0, 0.25)
        self.observe(0.1, 0.10)
        self.observe(0.2, 0.10)
        self.observe(0.3, 0.10)

        result = self.observe(0.4, 0.25)

        event = result["completed_event"]

        self.assertTrue(
            event["experimental_blink_candidate"]
        )

        self.assertFalse(event["prolonged"])

    def test_15_session_isolation(self):

        second = DrowsinessRuntime.from_config(CONFIG)

        for i in range(16):

            result = self.observe(i / 10, 0.10)

        self.assertTrue(result["long_closure"])

        other = second.update(
            0, 0.25,
            geometry_valid=True,
            face_count=1
        )

        self.assertFalse(other["long_closure"])

    def test_16_invalid_timestamp_order(self):

        self.observe(1.0, 0.25)

        with self.assertRaises(ValueError):

            self.observe(0.5, 0.25)

    def test_17_no_safety_claim(self):

        result = self.observe(0, 0.25)

        self.assertEqual(
            result["indicator"],
            "NO_INDICATOR_OBSERVED"
        )

        self.assertFalse(
            result["safety_assessment"]
        )

    def test_18_unverified_visibility(self):

        result = self.observe(
            0, 0.25,
            eye_visibility_ok=None
        )

        self.assertEqual(
            result["eye_visibility"], "UNVERIFIED"
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
