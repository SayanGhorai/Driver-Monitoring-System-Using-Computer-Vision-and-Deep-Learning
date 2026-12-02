"""DriverMonitor P1: conservative temporal phone-interaction *candidate* gate.

Development component, not a phone detector, not a driving-safety classifier.

Consumes evidence from future independent vision detectors. A phone seen in a
frame alone NEVER counts as use. A candidate requires a single assessable target,
confirmed driver/hand association, an in-vehicle scene, confident phone and hand
association observations on >=3 consecutive frames for >=0.75 seconds.

Vehicle motion is retained as UNKNOWN until an independently supported source
supplies it. Even when set to MOVING, outputs remain unvalidated candidates.

The existing VS-B3/VS-B4 pipeline and its MODEL_UNAVAILABLE guard are intentionally
untouched. This file uses only the Python standard library.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

VehicleMotion = Literal["MOVING", "STOPPED", "UNKNOWN"]


@dataclass(frozen=True)
class PhoneFrameEvidence:
    timestamp_s: float
    phone_detector_available: bool
    phone_detected: bool | None
    phone_confidence: float | None
    driver_hand_near_phone: bool | None
    hand_confidence: float | None
    face_count: int | None
    driver_association_supported: bool
    in_vehicle: bool | None
    vehicle_motion: VehicleMotion = "UNKNOWN"
    scene_cut: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.timestamp_s) or self.timestamp_s < 0:
            raise ValueError("timestamp_s must be a finite nonnegative number")
        if self.face_count is not None and (type(self.face_count) is not int or self.face_count < 0):
            raise ValueError("face_count must be a nonnegative integer or None")
        if self.vehicle_motion not in ("MOVING", "STOPPED", "UNKNOWN"):
            raise ValueError("vehicle_motion must be MOVING, STOPPED, or UNKNOWN")
        for name in ("phone_confidence", "hand_confidence"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f"{name} must be within [0, 1] or None")
        for name in (
            "phone_detector_available", "driver_association_supported", "scene_cut"
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        for name in ("phone_detected", "driver_hand_near_phone", "in_vehicle"):
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                raise ValueError(f"{name} must be boolean or None")


class PhoneUseTemporalGate:
    """Stateful, causal association of *provided* per-frame evidence.

    Do not call with invented phone/hand detections. Use one instance per video
    (not shared across users). The output has no validated 'phone use' label.
    """

    def __init__(
        self,
        min_duration_s: float = 0.75,
        min_positive_frames: int = 3,
        max_frame_gap_s: float = 0.5,
        min_phone_confidence: float = 0.5,
        min_hand_confidence: float = 0.5,
    ) -> None:
        if not math.isfinite(min_duration_s) or min_duration_s <= 0:
            raise ValueError("min_duration_s must be positive")
        if type(min_positive_frames) is not int or min_positive_frames < 2:
            raise ValueError("min_positive_frames must be >= 2")
        if not math.isfinite(max_frame_gap_s) or max_frame_gap_s <= 0:
            raise ValueError("max_frame_gap_s must be positive")
        for value in (min_phone_confidence, min_hand_confidence):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("confidence thresholds must be within [0, 1]")
        self.min_duration_s = min_duration_s
        self.min_positive_frames = min_positive_frames
        self.max_frame_gap_s = max_frame_gap_s
        self.min_phone_confidence = min_phone_confidence
        self.min_hand_confidence = min_hand_confidence
        self.events: list[dict] = []
        self._last_t: float | None = None
        self._last_positive_t: float | None = None
        self._start_t: float | None = None
        self._positive_frames = 0
        self._active_event: dict | None = None

    def _close_streak(self) -> None:
        if self._active_event is not None and self._active_event["end_s"] is None:
            self._active_event["end_s"] = self._last_positive_t
        self._start_t = None
        self._last_positive_t = None
        self._positive_frames = 0
        self._active_event = None

    def reset(self) -> None:
        """Clear stream state and events before processing a *new* video."""
        self._close_streak()
        self.events.clear()
        self._last_t = None

    def finalize(self) -> list[dict]:
        """Close a trailing candidate without creating new evidence."""
        self._close_streak()
        return list(self.events)

    def process(self, evidence: PhoneFrameEvidence) -> dict:
        t = evidence.timestamp_s
        if self._last_t is not None and t <= self._last_t:
            raise ValueError("Frame timestamps must be strictly increasing")
        gap = self._last_t is not None and (t - self._last_t) > self.max_frame_gap_s
        if gap or evidence.scene_cut:
            self._close_streak()
        self._last_t = t

        # This order avoids treating a missing detector or unassessable context
        # as negative evidence for a real-world behavior.
        if not evidence.phone_detector_available:
            status = "MODEL_UNAVAILABLE"
        elif evidence.in_vehicle is False:
            status = "NOT_IN_VEHICLE"
        elif evidence.in_vehicle is None:
            status = "SCENE_CONTEXT_UNKNOWN"
        elif evidence.face_count != 1:
            status = "TARGET_FACE_UNASSESSABLE"
        elif not evidence.driver_association_supported:
            status = "DRIVER_ASSOCIATION_UNAVAILABLE"
        elif evidence.phone_detected is None:
            status = "PHONE_EVIDENCE_UNAVAILABLE"
        elif evidence.phone_detected is False:
            status = "NO_PHONE_DETECTED"
        elif evidence.phone_confidence is None or evidence.phone_confidence < self.min_phone_confidence:
            status = "PHONE_LOW_CONFIDENCE"
        elif evidence.driver_hand_near_phone is None:
            status = "PHONE_VISIBLE_HAND_UNASSESSED"
        elif evidence.driver_hand_near_phone is False:
            status = "PHONE_VISIBLE_ONLY"
        elif evidence.hand_confidence is None or evidence.hand_confidence < self.min_hand_confidence:
            status = "HAND_LINK_LOW_CONFIDENCE"
        else:
            status = "POSITIVE_EVIDENCE"

        if status != "POSITIVE_EVIDENCE":
            self._close_streak()
            return {
                "timestamp_s": t,
                "status": status,
                "phone_use_confirmed": False,
                "vehicle_motion": evidence.vehicle_motion,
                "candidate_event": False,
            }

        if self._start_t is None:
            self._start_t = t
            self._positive_frames = 0
        self._positive_frames += 1
        self._last_positive_t = t
        duration = t - self._start_t
        eligible = duration >= self.min_duration_s and self._positive_frames >= self.min_positive_frames
        if eligible and self._active_event is None:
            self._active_event = {
                "type": "POSSIBLE_HANDHELD_PHONE_INTERACTION",
                "start_s": self._start_t,
                "detected_s": t,
                "end_s": None,
                "validation_status": "UNVALIDATED_CANDIDATE",
                "vehicle_motion_at_detection": evidence.vehicle_motion,
            }
            self.events.append(self._active_event)
        return {
            "timestamp_s": t,
            "status": "POSSIBLE_PHONE_INTERACTION" if eligible else "INSUFFICIENT_TEMPORAL_EVIDENCE",
            "phone_use_confirmed": False,
            "vehicle_motion": evidence.vehicle_motion,
            "candidate_event": self._active_event is not None,
            "evidence_frames_in_streak": self._positive_frames,
            "evidence_duration_s": round(duration, 6),
        }
