r"""DriverMonitor VS-B2.5 — fail-safe integration while head pose is uncalibrated.

Run from the original VS Code project root:

  .\drivermonitor_app\.venv\Scripts\python.exe .\drivermonitor_app\VS_B2_5_Guarded_Pose_Abstention_Test.py --video ".\drivermonitor_app\sample_videos\driver_sample.mp4"

Keep this script beside VS_B2_4_Guarded_Engine_Integration_Pilot.py and
VS_B2_Face_Feature_Pilot.py. Uses the SHA-256-verified saved runtime.

SAFETY / SCOPE
- Does not change the exported Kaggle engine or model files.
- Does not write images, videos, metrics, or other files.
- No head-gaze, distraction, medical drowsiness, or phone-use predictions.
- Its temporary *internal* neutral head coordinates only bypass the frozen
  engine's unsafe 'missing pose means distracted' branch. They are not
  observations. All pose-derived outputs are replaced with UNABLE_TO_ASSESS.
- The 60s drowsiness window is explicitly suppressed because its saved
  model also depends on head-pitch variability. No fake drowsiness inference
  may escape from this adapter.
- Eye/blink and simple MAR-rule observations remain *unvalidated candidates*.
This is an abstention safety test, NOT a head-angle calibration procedure.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from VS_B2_4_Guarded_Engine_Integration_Pilot import checked_engine
from VS_B2_Face_Feature_Pilot import ASSET, LEFT_EYE, RIGHT_EYE, MOUTH_OUTER, ratio


class UncalibratedPoseGuard:
    """Temporarily protect independent facial components from unreliable pose.

    The frozen engine has no pose-availability switch. Passing NaN pitch/yaw
    to it would eventually emit a false SUSTAINED_DISTRACTION event. Until the
    engine is updated and directionally validated, suppress that branch with
    neutral *internal control values*, and never expose them as measurements.
    """

    def __init__(self, engine):
        self.engine = engine
        self.frames_without_pose_claims = 0

    def process(self, t: float, *, face_detected: bool, left_ear=float('nan'),
                right_ear=float('nan'), mar=float('nan')):
        if not math.isfinite(t) or t < 0:
            raise ValueError('Source time must be finite and nonnegative')

        # Suppress ALL drowsiness inference while pose is uncalibrated. The
        # frozen model's pitch-variance feature would otherwise be fabricated.
        self.engine.window_history.clear()
        first_new_event = len(self.engine.events)
        if not face_detected:
            out = self.engine.process_frame(t, face_detected=False)
        else:
            # An internal *inert control input*, not measured yaw/pitch.
            # The app MUST replace the entire pose-dependent result below.
            out = self.engine.process_frame(
                t,
                left_ear=left_ear,
                right_ear=right_ear,
                mar=mar,
                yaw_deg=0.0,
                pitch_deg=0.0,
                face_detected=True,
                eye_assessable=(math.isfinite(left_ear) or math.isfinite(right_ear)),
            )

        generated = self.engine.events[first_new_event:]
        if any(ev.get('type') == 'SUSTAINED_DISTRACTION' for ev in generated):
            raise AssertionError('Frozen runtime produced a pose-only distraction event')
        if out['phone_state'] != 'MODEL_UNAVAILABLE':
            raise AssertionError('Unavailable phone-use model unexpectedly returned a result')

        # These pose-dependent fields MUST NOT be used by the UI or exports.
        out['yaw_deg'] = float('nan')
        out['pitch_deg'] = float('nan')
        out['attention_state'] = 'UNABLE_TO_ASSESS'
        out['attention_reason'] = ('HEAD_POSE_UNCALIBRATED' if face_detected
                                   else 'TARGET_FACE_NOT_DETECTED')
        out['sustained_distraction_status'] = 'UNABLE_TO_ASSESS'
        out['drowsiness_status'] = ('UNABLE_TO_ASSESS' if not face_detected or t >= 60
                                     else 'INSUFFICIENT_HISTORY')
        out['drowsiness_state'] = 'UNKNOWN'
        out['drowsiness_prob'] = float('nan')
        out['perclos_80'] = float('nan')
        out['drowsiness_reason'] = ('TARGET_FACE_NOT_DETECTED' if not face_detected else
                                    'HISTORY_TOO_SHORT' if t < 60 else
                                    'HEAD_POSE_UNCALIBRATED')
        out['phone_reason'] = 'BEHAVIOURAL_MODEL_UNAVAILABLE'
        out['yawn_evidence'] = 'MAR_RULE_ONLY_EXPERIMENTAL'
        self.frames_without_pose_claims += 1
        return out


def synthetic_missing_pose_test():
    """Test the actual frozen engine with a 65s imaginary visible face.

    No synthetic label or model prediction is reported as driver evidence.
    The test only proves that no false distraction/drowsiness claim escapes.
    """
    engine = checked_engine()
    guard = UncalibratedPoseGuard(engine)
    for second in range(66):
        out = guard.process(float(second), face_detected=True,
                            left_ear=0.32, right_ear=0.33, mar=0.15)
        assert out['attention_state'] == 'UNABLE_TO_ASSESS'
        assert out['sustained_distraction_status'] == 'UNABLE_TO_ASSESS'
        assert out['drowsiness_state'] == 'UNKNOWN'
        assert math.isnan(out['drowsiness_prob'])
        assert math.isnan(out['yaw_deg']) and math.isnan(out['pitch_deg'])
        assert out['phone_state'] == 'MODEL_UNAVAILABLE'
    assert not any(e.get('type') == 'SUSTAINED_DISTRACTION' for e in engine.events)
    assert guard.frames_without_pose_claims == 66
    print('Synthetic 65s missing-pose regression: PASS (no false attention/drowsiness alerts)')


def real_video_smoke(video: Path, max_frames: int):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError('Cannot open the provided video')
    engine = checked_engine()
    guard = UncalibratedPoseGuard(engine)
    counts = Counter()
    frames = 0
    last_ms = -1
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError('Missing or invalid video FPS')
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ASSET)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as landmarker:
            while frames < max_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                t = frames / fps  # FPS-derived timestamps for this short codec smoke test.
                stamp = max(last_ms + 1, round(t * 1000))
                last_ms = stamp
                rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                found = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), stamp
                )
                if not found.face_landmarks or len(found.face_landmarks[0]) <= 400:
                    counts['no_face'] += 1
                    out = guard.process(t, face_detected=False)
                else:
                    xy = np.asarray([(p.x, p.y) for p in found.face_landmarks[0]], dtype=np.float64)
                    out = guard.process(
                        t, face_detected=True,
                        left_ear=ratio(xy, LEFT_EYE),
                        right_ear=ratio(xy, RIGHT_EYE),
                        mar=ratio(xy, MOUTH_OUTER, mouth=True),
                    )
                    counts['face_detected'] += 1
                if out['attention_state'] != 'UNABLE_TO_ASSESS':
                    raise AssertionError('Uncalibrated face resulted in an attention claim')
                if out['drowsiness_state'] != 'UNKNOWN':
                    raise AssertionError('Uncalibrated pose resulted in a drowsiness claim')
                if out['phone_state'] != 'MODEL_UNAVAILABLE':
                    raise AssertionError('Phone behaviour was unexpectedly inferred')
                counts[out['eye_state']] += 1
                frames += 1
    finally:
        cap.release()

    if frames == 0:
        raise AssertionError('No frames decoded')
    if any(e.get('type') == 'SUSTAINED_DISTRACTION' for e in engine.events):
        raise AssertionError('False sustained distraction event escaped')
    print('Video:', video.name)
    print('Frames decoded/integrated:', frames)
    print('Frames with face:', counts['face_detected'])
    print('Frames without face:', counts['no_face'])
    print('Eye-state counts (unvalidated):',
          {k: v for k, v in counts.items() if k not in ('face_detected', 'no_face')})
    print('Attention and sustained distraction: UNABLE_TO_ASSESS (pose not calibrated)')
    print('Temporal drowsiness: NO PREDICTION (pose and history evidence inadequate)')
    print('Phone-use behaviour: MODEL_UNAVAILABLE')
    print('No false distraction events escaped: PASS')
    print('No source video, frozen engine, or model file was modified')
    print('VS-B2.5 GUARDED ABSTENTION TEST: PASS (technical safety check only)')


def main():
    p = argparse.ArgumentParser(description='DriverMonitor pose-uncalibrated abstention smoke test')
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--max-frames', type=int, default=90)
    args = p.parse_args()
    if not 1 <= args.max_frames <= 240:
        p.error('--max-frames must be between 1 and 240')
    path = args.video.expanduser().resolve()
    if not path.is_file() or not ASSET.is_file():
        raise FileNotFoundError('Required video or trusted Face Landmarker asset is missing')
    print('=== DriverMonitor VS-B2.5 | UNCALIBRATED-POSE SAFETY TEST ===')
    synthetic_missing_pose_test()
    real_video_smoke(path, args.max_frames)


if __name__ == '__main__':
    main()
