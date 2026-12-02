r"""DriverMonitor VS-B4 — export a guarded timeline, candidate events, and summary.

Run from the original Driver Monitor workspace root:
  .\drivermonitor_app\.venv\Scripts\python.exe .\drivermonitor_app\VS_B4_Export_Events_And_Summary.py --video ".\drivermonitor_app\sample_videos\driver_sample.mp4"

Reuses the VERIFIED local VS-B3/B2 feature and guard modules and the frozen
Kaggle engine. Does not change the existing annotated MP4, model, source video,
or thresholds. Does not perform network operations. Creates four new files in
`drivermonitor_app/outputs` and refuses to overwrite existing files.

CAVEATS:
  * Eye/blink and MAR-yawn events are UNVALIDATED RULE CANDIDATES, not labels.
  * Head pose is not calibrated: no attention, gaze or distraction predictions.
  * Drowsiness remains unavailable because head evidence is uncalibrated.
  * Phone-use behaviour has no trained model.
  * Time is frame_index/FPS, which approximates constant-FPS source timestamps.
  * This is an illustrative video-processing smoke test, not evaluation data.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from VS_B3_Annotated_Video_Pilot import checked_ratio
from VS_B2_4_Guarded_Engine_Integration_Pilot import checked_engine
from VS_B2_5_Guarded_Pose_Abstention_Test import UncalibratedPoseGuard
from VS_B2_Face_Feature_Pilot import ASSET, LEFT_EYE, RIGHT_EYE, MOUTH_OUTER

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "outputs"

TIMELINE_COLUMNS = [
    "frame_idx", "source_time_s", "timestamp_basis", "face_status",
    "eye_state_candidate", "left_ear", "right_ear", "mar",
    "eye_event_candidate", "mar_yawn_rule_active", "attention_status",
    "attention_reason", "drowsiness_status", "drowsiness_reason", "phone_status",
]
EVENT_COLUMNS = [
    "event_id", "event_type", "start_s", "end_s", "duration_s",
    "detection_time_s", "source_method", "validation_status", "note",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return round(number, 6) if math.isfinite(number) else ""


def safe_event(event: dict, index: int) -> dict:
    raw = str(event.get("type", ""))
    mapping = {
        "BLINK": ("CANDIDATE_BLINK", "EAR_HYSTERESIS_RULE",
                  "Unvalidated eye closure and reopening; not independently labeled."),
        "PROLONGED_CLOSURE": ("CANDIDATE_PROLONGED_EYE_CLOSURE", "EAR_DURATION_RULE",
                              "Unvalidated prolonged closure; not a microsleep diagnosis."),
        "YAWN_DETECTED": ("POSSIBLE_YAWN", "MAR_THRESHOLD_RULE",
                          "Experimental mouth-opening rule; saved yawn ML model not invoked."),
        "TRACKER_RESET": ("TRACKER_RESET_DIAGNOSTIC", "ENGINE_TIMESTAMP_CHECK",
                          "Processing-state reset only; not driver behaviour."),
    }
    if raw not in mapping:
        raise AssertionError(f"Unsupported event must not escape: {raw}")
    event_name, method, note = mapping[raw]
    start = safe_num(event.get("start_s", event.get("timestamp_s")))
    end = safe_num(event.get("end_s", event.get("trigger_t", event.get("detected_s"))))
    detected = safe_num(event.get("timestamp_s", event.get("trigger_t", event.get("detected_s", end))))
    duration = safe_num(event.get("duration_s", event.get("ongoing_s")))
    if duration == "" and start != "" and end != "":
        duration = safe_num(float(end) - float(start))
    if end == "" and start != "" and duration != "":
        end = safe_num(float(start) + float(duration))
    if detected == "" and end != "":
        detected = end
    return {
        "event_id": f"EV-{index:04d}", "event_type": event_name,
        "start_s": start, "end_s": end, "duration_s": duration,
        "detection_time_s": detected, "source_method": method,
        "validation_status": "DIAGNOSTIC" if raw == "TRACKER_RESET" else "UNVALIDATED_CANDIDATE",
        "note": note,
    }


def csv_bytes(columns: list[str], rows: list[dict]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n", extrasaction="raise")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return stream.getvalue().encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Guarded DriverMonitor CSV/JSON export pilot")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-frames", type=int, default=240)
    args = parser.parse_args()
    if not 1 <= args.max_frames <= 600:
        parser.error("--max-frames must be 1..600")

    video = args.video.expanduser().resolve()
    directory = args.output_dir.expanduser().resolve()
    if not video.is_file() or video.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise FileNotFoundError("Choose an existing supported video file")
    if video.stat().st_size > 250 * 1024 * 1024:
        raise ValueError("VS-B4 pilot only: video must be under 250 MB")
    if not ASSET.is_file():
        raise FileNotFoundError(f"Trusted MediaPipe asset missing: {ASSET}")

    base = video.stem
    targets = {
        "timeline": directory / f"{base}_timeline.csv",
        "events": directory / f"{base}_events.csv",
        "summary": directory / f"{base}_summary.json",
        "manifest": directory / f"{base}_export_manifest.json",
    }
    for name, path in targets.items():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing {name}: {path}")
    if any(path.resolve() == video for path in targets.values()):
        raise ValueError("An output cannot replace the source video")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("OpenCV cannot open the video")
    frames = 0
    face_counts = Counter()
    eye_counts = Counter()
    timeline = []
    last_stamp_ms = -1
    engine = checked_engine()
    guard = UncalibratedPoseGuard(engine)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(fps) or not 1 <= fps <= 120:
        cap.release()
        raise RuntimeError("Missing or invalid frame rate")
    if width <= 0 or height <= 0 or width > 1920 or height > 1080:
        cap.release()
        raise RuntimeError("Invalid or unsupported pilot dimensions")

    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ASSET)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=2,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    try:
        with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as detector:
            while frames < args.max_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                if bgr is None or bgr.shape != (height, width, 3):
                    raise RuntimeError(f"Unexpected video frame at index {frames}")
                t = frames / fps
                stamp_ms = max(last_stamp_ms + 1, round(t * 1000))
                last_stamp_ms = stamp_ms
                rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                found = detector.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), stamp_ms
                )
                faces = found.face_landmarks
                left = right = mouth = math.nan
                if len(faces) == 1 and len(faces[0]) > 400:
                    face_status = "ONE_FACE"
                    xy = np.asarray([(p.x, p.y) for p in faces[0]], dtype=np.float64)
                    left = checked_ratio(xy, LEFT_EYE)
                    right = checked_ratio(xy, RIGHT_EYE)
                    mouth = checked_ratio(xy, MOUTH_OUTER, mouth=True)
                    output = guard.process(t, face_detected=True,
                                           left_ear=left, right_ear=right, mar=mouth)
                else:
                    face_status = "MULTIPLE_FACES_AMBIGUOUS" if len(faces) > 1 else "NO_USABLE_FACE"
                    output = guard.process(t, face_detected=False)
                face_counts[face_status] += 1
                eye_counts[str(output.get("eye_state", "UNABLE_TO_ASSESS"))] += 1
                if output.get("attention_state") != "UNABLE_TO_ASSESS":
                    raise AssertionError("Uncalibrated attention produced a prediction")
                if output.get("drowsiness_state") != "UNKNOWN":
                    raise AssertionError("Unsupported drowsiness prediction escaped")
                if output.get("phone_state") != "MODEL_UNAVAILABLE":
                    raise AssertionError("Unsupported phone-use prediction escaped")
                if output.get("sustained_distraction_status") != "UNABLE_TO_ASSESS":
                    raise AssertionError("Uncalibrated distraction produced a prediction")

                candidate_eye = str(output.get("eye_event", "NONE"))
                if candidate_eye == "MICROSLEEP_ALARM":
                    candidate_eye = "POSSIBLE_LONG_EYE_CLOSURE_RULE_ONLY"
                elif candidate_eye not in {
                    "NONE", "BLINK", "PROLONGED_CLOSURE", "PROLONGED_CLOSURE_COMPLETED"
                }:
                    candidate_eye = "UNKNOWN_RULE_OUTPUT"
                timeline.append({
                    "frame_idx": frames,
                    "source_time_s": round(t, 6),
                    "timestamp_basis": "CONSTANT_FPS_APPROXIMATION",
                    "face_status": face_status,
                    "eye_state_candidate": output.get("eye_state", "UNABLE_TO_ASSESS"),
                    "left_ear": safe_num(left),
                    "right_ear": safe_num(right),
                    "mar": safe_num(mouth),
                    "eye_event_candidate": candidate_eye,
                    "mar_yawn_rule_active": bool(output.get("yawn_active", False)),
                    "attention_status": "UNABLE_TO_ASSESS",
                    "attention_reason": output.get("attention_reason", "HEAD_POSE_UNCALIBRATED"),
                    "drowsiness_status": "NOT_ASSESSED",
                    "drowsiness_reason": output.get("drowsiness_reason", "HEAD_POSE_UNCALIBRATED"),
                    "phone_status": "MODEL_UNAVAILABLE",
                })
                frames += 1
    finally:
        cap.release()

    if not frames:
        raise RuntimeError("No valid source frames decoded")
    if len(timeline) != frames:
        raise AssertionError("A timeline row is required for every decoded frame")
    if any(float(timeline[i]["source_time_s"]) <= float(timeline[i-1]["source_time_s"])
           for i in range(1, len(timeline))):
        raise AssertionError("Video timestamps must be monotonically increasing")
    if any(event.get("type") == "SUSTAINED_DISTRACTION" for event in engine.events):
        raise AssertionError("Uncalibrated distraction alert escaped")
    events = [safe_event(event, i) for i, event in enumerate(engine.events, 1)]
    event_counts = Counter(row["event_type"] for row in events)
    summary = {
        "project": "DriverMonitor",
        "milestone": "VS-B4",
        "evaluation_type": "LOCAL_TECHNICAL_PREVIEW_NOT_ACCURACY_EVALUATION",
        "input_file": video.name,
        "input_sha256": sha256_file(video),
        "reported_source_frames": reported_frames,
        "frames_processed": frames,
        "fps_reported": fps,
        "video_time_analyzed_seconds": round(frames / fps, 6),
        "resolution": [width, height],
        "timestamp_basis": "FRAME_INDEX_DIVIDED_BY_NOMINAL_FPS",
        "face_status_counts": dict(face_counts),
        "eye_state_candidate_counts": dict(eye_counts),
        "candidate_event_counts": dict(event_counts),
        "candidate_event_total": len(events),
        "capability_status": {
            "eye_state": "UNVALIDATED_GEOMETRIC_RULE",
            "blink_events": "UNVALIDATED_EAR_RULE_CANDIDATES",
            "yawning": "EXPERIMENTAL_MAR_RULE_ONLY_SAVED_ML_MODEL_NOT_INVOKED",
            "attention": "UNABLE_TO_ASSESS_UNCALIBRATED_HEAD_POSE",
            "sustained_distraction": "UNABLE_TO_ASSESS_UNCALIBRATED_HEAD_POSE",
            "drowsiness": "NOT_ASSESSED_INSUFFICIENT_VALID_EVIDENCE",
            "phone_use": "MODEL_UNAVAILABLE",
            "vehicle_motion": "UNKNOWN",
        },
        "constraints": [
            "This sample is an illustrative video-processing smoke test, not a labeled benchmark.",
            "Facial landmarks and rule events are not independently validated ground truth.",
            "No predictions of road gaze, distraction, drowsiness, or phone-use behaviour.",
            "The saved yawn machine-learning model is not called by the exported engine.",
            "The input may use variable frame rate; this pilot uses nominal-FPS time estimates.",
            "No certified driving safety assessment is provided.",
        ],
        "source_files_modified": False,
        "frozen_models_modified": False,
    }

    payloads = {
        "timeline": csv_bytes(TIMELINE_COLUMNS, timeline),
        "events": csv_bytes(EVENT_COLUMNS, events),
        "summary": (json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"),
    }
    manifest = {
        "stage": "VS-B4",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_video_sha256": summary["input_sha256"],
        "outputs": {
            key: {"filename": targets[key].name, "bytes": len(content),
                  "sha256": hashlib.sha256(content).hexdigest()}
            for key, content in payloads.items()
        },
        "notes": "Unvalidated observation/export smoke test; no source/model mutation.",
    }
    payloads["manifest"] = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8")

    directory.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for key in ("timeline", "events", "summary", "manifest"):
            target = targets[key]
            # 'xb': create-only; never overwrite an existing B4 export.
            with target.open("xb") as handle:
                created.append(target)
                handle.write(payloads[key])
        for key in ("timeline", "events", "summary", "manifest"):
            if hashlib.sha256(targets[key].read_bytes()).digest() != hashlib.sha256(payloads[key]).digest():
                raise AssertionError(f"Export integrity error: {key}")
        with targets["timeline"].open("r", encoding="utf-8", newline="") as handle:
            if sum(1 for _ in csv.DictReader(handle)) != frames:
                raise AssertionError("Exported timeline row count mismatch")
        with targets["events"].open("r", encoding="utf-8", newline="") as handle:
            if sum(1 for _ in csv.DictReader(handle)) != len(events):
                raise AssertionError("Exported event count mismatch")
        if json.loads(targets["summary"].read_text(encoding="utf-8"))["frames_processed"] != frames:
            raise AssertionError("Summary reload mismatch")
    except Exception:
        # Only clean up outputs this invocation created; pre-existing files untouched.
        for target in created:
            target.unlink(missing_ok=True)
        raise

    print("=== DriverMonitor VS-B4 | GUARDED TIMELINE / EVENT EXPORT ===")
    print("Input:", video.name)
    print("Frames processed:", frames)
    print("Face states:", dict(face_counts))
    print("Eye observations (UNVALIDATED):", dict(eye_counts))
    print("Event candidates (UNVALIDATED):", dict(event_counts))
    print("Attention / distraction: UNABLE_TO_ASSESS (no pose calibration)")
    print("Drowsiness: NOT_ASSESSED (no valid calibrated history)")
    print("Phone use: MODEL_UNAVAILABLE")
    print("Yawn ML model: NOT CONNECTED")
    for key in ("timeline", "events", "summary", "manifest"):
        print(f"Saved {targets[key].name} ({targets[key].stat().st_size} bytes)")
    print("CSV/JSON reload and SHA-256 checks: PASS")
    print("Source video, annotated MP4, saved models and engine: UNCHANGED")
    print("VS-B4 EXPORT PILOT: PASS (technical verification; not safety accuracy)")


if __name__ == "__main__":
    main()
