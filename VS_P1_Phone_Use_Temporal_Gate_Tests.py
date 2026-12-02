"""Targeted unit tests for the new phone-interaction gate; no ML downloads."""

import unittest
from VS_P1_Phone_Use_Temporal_Gate import PhoneFrameEvidence, PhoneUseTemporalGate


def sample(t: float, **overrides) -> PhoneFrameEvidence:
    data = dict(
        timestamp_s=t,
        phone_detector_available=True,
        phone_detected=True,
        phone_confidence=0.94,
        driver_hand_near_phone=True,
        hand_confidence=0.89,
        face_count=1,
        driver_association_supported=True,
        in_vehicle=True,
        vehicle_motion="UNKNOWN",
        scene_cut=False,
    )
    data.update(overrides)
    return PhoneFrameEvidence(**data)


class TemporalGateTests(unittest.TestCase):
    def test_sustained_association_creates_one_unvalidated_event(self):
        gate = PhoneUseTemporalGate()
        results = [gate.process(sample(t)) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
        self.assertEqual(results[2]["status"], "INSUFFICIENT_TEMPORAL_EVIDENCE")
        self.assertEqual(results[3]["status"], "POSSIBLE_PHONE_INTERACTION")
        self.assertEqual(results[4]["status"], "POSSIBLE_PHONE_INTERACTION")
        self.assertEqual(len(gate.events), 1)
        self.assertEqual(gate.events[0]["validation_status"], "UNVALIDATED_CANDIDATE")
        self.assertFalse(results[-1]["phone_use_confirmed"])
        self.assertEqual(gate.events[0]["vehicle_motion_at_detection"], "UNKNOWN")
        gate.finalize()
        self.assertEqual(gate.events[0]["end_s"], 1.0)

    def test_phone_presence_alone_is_not_use(self):
        gate = PhoneUseTemporalGate()
        for t in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
            state = gate.process(sample(t, driver_hand_near_phone=False))
            self.assertEqual(state["status"], "PHONE_VISIBLE_ONLY")
        self.assertEqual(gate.events, [])

    def test_no_detector_means_model_unavailable(self):
        gate = PhoneUseTemporalGate()
        state = gate.process(sample(0.0, phone_detector_available=False,
                                    phone_detected=None, phone_confidence=None))
        self.assertEqual(state["status"], "MODEL_UNAVAILABLE")
        self.assertFalse(state["candidate_event"])

    def test_non_vehicle_or_unknown_scene_cannot_create_event(self):
        for context, expected in ((None, "SCENE_CONTEXT_UNKNOWN"),
                                  (False, "NOT_IN_VEHICLE")):
            gate = PhoneUseTemporalGate()
            for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                state = gate.process(sample(t, in_vehicle=context))
                self.assertEqual(state["status"], expected)
            self.assertEqual(gate.events, [])

    def test_missing_target_driver_association_or_ambiguous_faces(self):
        for changes, expected in (
            ({"face_count": 2}, "TARGET_FACE_UNASSESSABLE"),
            ({"face_count": 0}, "TARGET_FACE_UNASSESSABLE"),
            ({"driver_association_supported": False}, "DRIVER_ASSOCIATION_UNAVAILABLE"),
        ):
            gate = PhoneUseTemporalGate()
            for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                state = gate.process(sample(t, **changes))
                self.assertEqual(state["status"], expected)
            self.assertFalse(gate.events)

    def test_short_contact_does_not_trigger(self):
        gate = PhoneUseTemporalGate()
        for t in (0, 0.25, 0.5):
            state = gate.process(sample(t))
            self.assertEqual(state["status"], "INSUFFICIENT_TEMPORAL_EVIDENCE")
        self.assertEqual(gate.events, [])

    def test_gap_resets_streak(self):
        gate = PhoneUseTemporalGate()
        for t in (0, 0.25, 0.5, 1.25, 1.5):
            state = gate.process(sample(t))
        self.assertEqual(state["status"], "INSUFFICIENT_TEMPORAL_EVIDENCE")
        self.assertEqual(gate.events, [])

    def test_scene_cut_and_face_loss_reset_streak(self):
        for interruption in (dict(scene_cut=True), dict(face_count=0)):
            gate = PhoneUseTemporalGate()
            for t in (0.0, 0.25, 0.5):
                gate.process(sample(t))
            gate.process(sample(0.75, **interruption))
            state = gate.process(sample(1.0))
            self.assertEqual(state["status"], "INSUFFICIENT_TEMPORAL_EVIDENCE")
            self.assertEqual(gate.events, [])

    def test_low_confidence_blocks_candidate(self):
        for override in (dict(phone_confidence=0.12),
                         dict(hand_confidence=0.12),
                         dict(driver_hand_near_phone=None)):
            gate = PhoneUseTemporalGate()
            for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                gate.process(sample(t, **override))
            self.assertEqual(gate.events, [])

    def test_timestamps_strictly_increasing(self):
        gate = PhoneUseTemporalGate()
        gate.process(sample(0))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            gate.process(sample(0))
        with self.assertRaisesRegex(ValueError, "finite nonnegative"):
            gate.process(sample(-0.2))

    def test_separate_sessions_do_not_share_events(self):
        a, b = PhoneUseTemporalGate(), PhoneUseTemporalGate()
        for t in (0, 0.25, 0.5, 0.75):
            a.process(sample(t))
            b.process(sample(t, driver_hand_near_phone=False))
        self.assertEqual(len(a.events), 1)
        self.assertEqual(len(b.events), 0)
        a.reset()
        self.assertEqual(len(b.events), 0)

    def test_nonconsecutive_evidence_does_not_accumulate(self):
        gate = PhoneUseTemporalGate()
        for t in (0, 0.25, 0.5):
            gate.process(sample(t))
        gate.process(sample(0.75, phone_detected=False))
        for t in (1.0, 1.25, 1.5):
            state = gate.process(sample(t))
        self.assertEqual(state["status"], "INSUFFICIENT_TEMPORAL_EVIDENCE")
        self.assertEqual(gate.events, [])

    def test_completed_candidate_closes_on_missing_evidence(self):
        gate = PhoneUseTemporalGate()
        for t in (0, 0.25, 0.5, 0.75):
            gate.process(sample(t))
        gate.process(sample(1.0, phone_detected=False))
        self.assertEqual(len(gate.events), 1)
        self.assertEqual(gate.events[0]["end_s"], 0.75)


if __name__ == "__main__":
    unittest.main(verbosity=2)
