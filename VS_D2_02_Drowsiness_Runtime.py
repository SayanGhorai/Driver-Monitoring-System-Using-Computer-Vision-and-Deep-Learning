"""Experimental temporal eye-closure detection for DriverMonitor."""

from collections import deque
from pathlib import Path
import json
import math


class DrowsinessRuntime:

    def __init__(self, config):

        self.policy = config["temporal_policy"]

        self.threshold = float(
            self.policy["ear_threshold"]
        )

        self.prolonged_s = float(
            self.policy["prolonged_closure_s"]
        )

        self.long_s = float(
            self.policy["long_closure_s"]
        )

        self.window_s = float(
            self.policy["perclos_window_s"]
        )

        self.minimum_coverage = float(
            self.policy["minimum_valid_coverage"]
        )

        self.elevated_threshold = float(
            self.policy["perclos_candidate_threshold"]
        )

        self.max_gap_s = float(
            config["runtime_safeguards"][
                "maximum_timestamp_gap_s"
            ]
        )

        self.blink_min_s = float(
            self.policy["blink_min_s"]
        )

        self.blink_max_s = float(
            self.policy["blink_max_s"]
        )

        assert 0 < self.threshold < 1
        assert 0 < self.prolonged_s < self.long_s
        assert self.window_s > 0
        assert 0 < self.minimum_coverage <= 1
        assert 0 < self.elevated_threshold <= 1
        assert self.max_gap_s > 0

        self.reset()

    @classmethod
    def from_config(cls, path):

        config = json.loads(
            Path(path).read_text(encoding="utf-8-sig")
        )

        return cls(config)

    def reset(self):

        self.first_timestamp = None
        self.previous_timestamp = None
        self.previous_state = "UNKNOWN"

        self.closure_start = None
        self.closure_start_observed = False

        self.intervals = deque()

    def classify(
        self,
        mean_ear,
        geometry_valid,
        face_count,
        eye_visibility_ok
    ):

        if face_count != 1 or not geometry_valid:

            return "UNKNOWN"

        if eye_visibility_ok is False:

            return "UNKNOWN"

        try:

            ear = float(mean_ear)

        except (TypeError, ValueError):

            return "UNKNOWN"

        if not math.isfinite(ear) or ear < 0:

            return "UNKNOWN"

        return (
            "CLOSED"
            if ear <= self.threshold
            else "OPEN"
        )

    def closed_eye_fraction(self, timestamp):

        cutoff = timestamp - self.window_s

        while (
            self.intervals
            and self.intervals[0][1] <= cutoff
        ):

            self.intervals.popleft()

        if (
            timestamp - self.first_timestamp
            < self.window_s - 1e-9
        ):

            return None, None, "INSUFFICIENT_DURATION"

        valid_duration = 0.0
        closed_duration = 0.0

        for start, end, state in self.intervals:

            duration = max(
                0.0,
                end - max(start, cutoff)
            )

            if state in ("OPEN", "CLOSED"):

                valid_duration += duration

                if state == "CLOSED":

                    closed_duration += duration

        coverage = min(
            1.0,
            valid_duration / self.window_s
        )

        if (
            coverage < self.minimum_coverage - 1e-9
            or valid_duration <= 0
        ):

            return (
                None,
                coverage,
                "INSUFFICIENT_COVERAGE"
            )

        fraction = closed_duration / valid_duration

        return fraction, coverage, "AVAILABLE"

    def update(
        self,
        timestamp_s,
        mean_ear=None,
        *,
        geometry_valid=False,
        face_count=0,
        eye_visibility_ok=None,
        scene_changed=False
    ):

        timestamp = float(timestamp_s)

        if not math.isfinite(timestamp) or timestamp < 0:

            raise ValueError("Invalid timestamp.")

        reset_reason = None

        if scene_changed:

            self.reset()

            reset_reason = "SCENE_CHANGE"

        if self.previous_timestamp is not None:

            delta = timestamp - self.previous_timestamp

            if delta <= 0:

                raise ValueError(
                    "Timestamps must increase strictly."
                )

            if delta > self.max_gap_s + 1e-9:

                self.reset()

                reset_reason = "TIMESTAMP_GAP"

        state = self.classify(
            mean_ear,
            geometry_valid,
            face_count,
            eye_visibility_ok
        )

        if self.first_timestamp is None:

            self.first_timestamp = timestamp

        previous_state = self.previous_state
        previous_timestamp = self.previous_timestamp

        # Unknown observations do not contribute valid
        # time to the rolling closed-eye fraction.

        if previous_timestamp is not None:

            interval_state = (
                previous_state
                if (
                    previous_state != "UNKNOWN"
                    and state != "UNKNOWN"
                )
                else "UNKNOWN"
            )

            self.intervals.append((
                previous_timestamp,
                timestamp,
                interval_state
            ))

        completed_event = None

        if state == "CLOSED":

            if self.closure_start is None:

                self.closure_start = timestamp

                self.closure_start_observed = (
                    previous_state == "OPEN"
                )

            closure_duration = (
                timestamp - self.closure_start
            )

        else:

            closure_duration = 0.0

            if self.closure_start is not None:

                duration = (
                    previous_timestamp
                    - self.closure_start
                )

                boundary_uncertain = (
                    not self.closure_start_observed
                    or state != "OPEN"
                )

                completed_event = {
                    "start_s": self.closure_start,
                    "end_s": previous_timestamp,
                    "observed_duration_s": duration,
                    "boundary_uncertain": boundary_uncertain,
                    "end_reason": state,

                    "prolonged": (
                        duration >= self.prolonged_s - 1e-9
                    ),

                    "long_closure": (
                        duration >= self.long_s - 1e-9
                    ),

                    "experimental_blink_candidate": (
                        not boundary_uncertain
                        and duration >= self.blink_min_s - 1e-9
                        and duration <= self.blink_max_s + 1e-9
                    )
                }

            self.closure_start = None

            self.closure_start_observed = False

        fraction, coverage, perclos_status = (
            self.closed_eye_fraction(timestamp)
        )

        prolonged = (
            state == "CLOSED"
            and closure_duration >= self.prolonged_s - 1e-9
        )

        long_closure = (
            state == "CLOSED"
            and closure_duration >= self.long_s - 1e-9
        )

        elevated = (
            None
            if fraction is None
            else fraction >= self.elevated_threshold
        )

        if state == "UNKNOWN":

            indicator = "UNKNOWN"

        elif long_closure:

            indicator = "LONG_EYE_CLOSURE"

        elif prolonged:

            indicator = "PROLONGED_EYE_CLOSURE"

        elif elevated:

            indicator = "ELEVATED_CLOSURE_FRACTION"

        else:

            indicator = "NO_INDICATOR_OBSERVED"

        self.previous_timestamp = timestamp

        self.previous_state = state

        return {
            "timestamp_s": timestamp,
            "eye_state": state,
            "eye_visibility": (
                "VERIFIED"
                if eye_visibility_ok is True
                else (
                    "OBSCURED"
                    if eye_visibility_ok is False
                    else "UNVERIFIED"
                )
            ),
            "observed_closure_s": closure_duration,
            "prolonged_closure": prolonged,
            "long_closure": long_closure,
            "completed_event": completed_event,
            "closed_eye_fraction_proxy": fraction,
            "perclos_valid_coverage": coverage,
            "perclos_status": perclos_status,
            "elevated_closure_fraction": elevated,
            "indicator": indicator,
            "reset_reason": reset_reason,
            "safety_assessment": False
        }
