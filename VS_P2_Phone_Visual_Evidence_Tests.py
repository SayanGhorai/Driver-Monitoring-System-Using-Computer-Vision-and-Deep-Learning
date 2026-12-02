"""Offline P2 tests: mocks for unavailable detector weights; no downloads."""
import unittest
import numpy as np
from VS_P2_Phone_Visual_Evidence import (
    Box, HandPoints, PhoneVisualPipeline, observe_visual,
    decode_yolov8_onnx_phone_output,
)


class FakeDetector:
    def __init__(self, detections):
        self.detections = detections
    def detect(self, frame, timestamp_s):
        return self.detections


class P2Tests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((100, 200, 3), dtype=np.uint8)
        self.phone = Box(80, 25, 115, 75, 0.91)
        self.near = HandPoints(((96, 45), (99, 51)))
        self.far = HandPoints(((10, 10), (14, 14)))

    def test_no_phone_detector_abstains(self):
        pipeline = PhoneVisualPipeline()
        row = pipeline.process(self.frame, 0)
        self.assertEqual(row['visual_status'], 'PHONE_DETECTOR_UNAVAILABLE')
        self.assertEqual(row['p1_status'], 'MODEL_UNAVAILABLE')
        self.assertFalse(row['phone_use_confirmed'])

    def test_phone_presence_not_phone_use(self):
        pipe = PhoneVisualPipeline(phone_detector=FakeDetector([self.phone]))
        row = pipe.process(self.frame, 0)
        self.assertEqual(row['visual_status'], 'PHONE_VISIBLE_HAND_DETECTOR_UNAVAILABLE')
        self.assertFalse(row['phone_use_confirmed'])
        self.assertEqual(pipe.gate.events, [])

    def test_hand_near_phone_is_geometry_only(self):
        pipe = PhoneVisualPipeline(FakeDetector([self.phone]), FakeDetector([self.near]), FakeDetector(1))
        for k in range(7):
            row = pipe.process(self.frame, k * .25)
            self.assertEqual(row['visual_status'], 'PHONE_HAND_PROXIMITY_UNVALIDATED')
            self.assertTrue(row['hand_near_phone_unvalidated'])
            self.assertEqual(row['driver_association'], 'NOT_ESTABLISHED')
            self.assertEqual(row['in_vehicle'], 'UNKNOWN')
        self.assertEqual(pipe.gate.events, [])

    def test_hand_far_from_phone_does_not_trigger(self):
        row = observe_visual([self.phone], [self.far])
        self.assertEqual(row['status'], 'PHONE_VISIBLE_HAND_FAR')
        self.assertFalse(row['hand_near_phone'])

    def test_hand_detector_reports_no_hands(self):
        row = observe_visual([self.phone], [])
        self.assertEqual(row['status'], 'PHONE_VISIBLE_NO_HAND_FOUND')
        self.assertFalse(row['hand_near_phone'])

    def test_missing_phone_and_low_confidence(self):
        for phones in ([], [Box(80, 25, 115, 75, 0.12)]):
            row = observe_visual(phones, [self.near])
            self.assertEqual(row['status'], 'NO_PHONE_DETECTED')

    def test_no_inference_from_one_face(self):
        pipe = PhoneVisualPipeline(FakeDetector([self.phone]), FakeDetector([self.near]), FakeDetector(1))
        row = pipe.process(self.frame, 0)
        self.assertFalse(row['phone_use_confirmed'])
        self.assertEqual(row['p1_status'], 'SCENE_CONTEXT_UNKNOWN')

    def test_multiple_faces_still_abstain(self):
        pipe = PhoneVisualPipeline(FakeDetector([self.phone]), FakeDetector([self.near]), FakeDetector(2))
        row = pipe.process(self.frame, 0)
        self.assertEqual(row['faces_detected'], 2)
        self.assertEqual(pipe.gate.events, [])

    def test_box_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            Box(5, 5, 5, 10, 0.8)
        with self.assertRaises(ValueError):
            Box(5, 5, 6, 10, float('nan'))

    def test_yolov8_raw_coco80_phones_decode(self):
        # 200x100 source with 640x640 letterbox => scale=3.2, top pad=160.
        # Phone object at source (80,25,120,75) => ONNX center(320,320) size(128,160).
        raw = np.zeros((1, 84, 2), dtype=np.float32)
        raw[0, :4, 0] = [320, 320, 128, 160]
        raw[0, 4 + 67, 0] = .93
        raw[0, :4, 1] = [160, 320, 100, 100]
        raw[0, 4 + 0, 1] = .96  # class person MUST NOT become phone
        boxes = decode_yolov8_onnx_phone_output(raw, self.frame.shape)
        self.assertEqual(len(boxes), 1)
        self.assertAlmostEqual(boxes[0].x1, 80., places=2)
        self.assertAlmostEqual(boxes[0].y1, 25., places=2)
        self.assertAlmostEqual(boxes[0].x2, 120., places=2)
        self.assertAlmostEqual(boxes[0].y2, 75., places=2)

    def test_yolov8_nms_avoids_duplicate_phones(self):
        raw = np.zeros((1, 2, 84), dtype=np.float32)
        raw[0, 0, :4] = [320, 320, 128, 160]
        raw[0, 0, 4+67] = .90
        raw[0, 1, :4] = [322, 322, 128, 160]
        raw[0, 1, 4+67] = .87
        boxes = decode_yolov8_onnx_phone_output(raw, self.frame.shape)
        self.assertEqual(len(boxes), 1)

    def test_rejects_unrecognized_onnx_layout(self):
        with self.assertRaisesRegex(ValueError, '84-channel'):
            decode_yolov8_onnx_phone_output(np.zeros((1, 25200, 85)), self.frame.shape)

    def test_gate_timestamps_are_strict(self):
        pipe = PhoneVisualPipeline()
        pipe.process(self.frame, 0)
        with self.assertRaises(ValueError):
            pipe.process(self.frame, 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
