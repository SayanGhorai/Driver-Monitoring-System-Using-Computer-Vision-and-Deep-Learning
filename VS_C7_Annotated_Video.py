r"""DriverMonitor VS-B3 — conservative, locally annotated video preview.

Save this script beside your VS-B2 scripts inside ``drivermonitor_app``.

Usage from the Driver Monitor VS Code workspace root:
  .\drivermonitor_app\.venv\Scripts\python.exe .\drivermonitor_app\VS_B3_Annotated_Video_Pilot.py --video ".\drivermonitor_app\sample_videos\driver_sample.mp4"

Writes ONE newly created, local annotated MP4 to ``drivermonitor_app/outputs``.
Does NOT change the input video, frozen Kaggle engine, models or configs.
Refuses to overwrite an existing output. No network access or downloads.

IMPORTANT scientific boundaries:
- This is a coding/visualization smoke test, NOT evaluated driver safety.
- The original head-pose estimate is uncalibrated. Do not output attention,
  gaze, head-angle, or sustained-distraction predictions.
- Drowsiness is not inferred from an uncalibrated head-pose feature.
- Phone-use behaviour is not implemented.
- The eye state is a threshold-rule candidate, not a ground-truth label.
- The saved yawn ML classifier is NOT invoked in the exported runtime.
- FPS-derived timestamps are only an approximation for this constant-FPS clip;
  a later application stage must address variable-frame-rate timestamps.
- Any selected face can change across frames. Multiple faces are marked
  ambiguous instead of choosing one silently. This is not identity tracking.
"""
from __future__ import annotations

import argparse
import json
from VS_D2_05_C7_Evidence import load_evidence, file_sha, annotation_lines
import math
import time
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from VS_B2_4_Guarded_Engine_Integration_Pilot import checked_engine
from VS_B2_5_Guarded_Pose_Abstention_Test import UncalibratedPoseGuard
from VS_B2_Face_Feature_Pilot import ASSET, LEFT_EYE, RIGHT_EYE, MOUTH_OUTER, ratio

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "outputs" / "driver_sample_annotated.mp4"


def checked_ratio(points: np.ndarray, idx: tuple[int, ...], mouth: bool = False) -> float:
    value = float(ratio(points, idx, mouth=mouth))
    return value if math.isfinite(value) else math.nan


def draw_oval_points(img: np.ndarray, points: np.ndarray, ids: tuple[int, ...], bgr):
    h, w = img.shape[:2]
    for idx in ids:
        x = int(np.clip(points[idx, 0] * w, 0, w - 1))
        y = int(np.clip(points[idx, 1] * h, 0, h - 1))
        cv2.circle(img, (x, y), 3, bgr, -1, cv2.LINE_AA)


def draw_text(img: np.ndarray, lines: list[str], source_t: float) -> None:
    h, w = img.shape[:2]
    scale = max(0.52, min(0.78, w / 1500))
    thickness = 1 if scale < 0.68 else 2
    line_h = max(24, int(scale * 35))
    panel_h = len(lines) * line_h + 26
    panel_w = min(w, max(520, int(w * 0.64)))
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, min(h, panel_h)), (16, 20, 27), -1)
    cv2.addWeighted(overlay, 0.78, img, 0.22, 0, img)
    for i, line in enumerate(lines):
        y = 27 + i * line_h
        if y > h - 8:
            break
        color = (238, 238, 238)
        if line.startswith("EYES"):
            color = (183, 240, 183)
        elif "UNAVAILABLE" in line or "NOT ASSESSED" in line:
            color = (176, 214, 247)
        cv2.putText(img, line[:100], (15, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA)

    footer = f"PROTOTYPE PREVIEW - NOT A SAFETY ASSESSMENT | t={source_t:.2f}s"
    foot_scale = max(0.38, min(0.62, w / 2000))
    (fw, fh), _ = cv2.getTextSize(footer, cv2.FONT_HERSHEY_SIMPLEX, foot_scale, 1)
    cv2.rectangle(img, (0, max(0, h - fh - 17)), (min(w, fw + 18), h),
                  (16, 20, 27), -1)
    cv2.putText(img, footer, (9, h - 8), cv2.FONT_HERSHEY_SIMPLEX,
                foot_scale, (250, 250, 250), 1, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description="DriverMonitor guarded annotated MP4 pilot")
    parser.add_argument("--video", type=Path, required=True, help="Existing input MP4/AVI")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT,
                        help="New output MP4; refused if already present")
    parser.add_argument("--max-frames", type=int, default=240,
                        help="Safety cap, 1..600 frames (default 240)")
    parser.add_argument("--d2-report", type=Path, required=True)
    args = parser.parse_args()
    if args.d2_report.exists():
        raise FileExistsError("D2 report already exists")
    if not 1 <= args.max_frames <= 600:
        parser.error("--max-frames must be between 1 and 600")

    video = args.video.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Input video not found: {video}")
    if video.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise ValueError("Unexpected input extension")
    if output.suffix.lower() != ".mp4":
        raise ValueError("Output must end in .mp4")
    if args.d2_report.resolve() in {video, output}:
        raise ValueError("D2 report path must differ from input and output")
    if video == output:
        raise ValueError("Output path must not equal the input video path")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if not ASSET.is_file():
        raise FileNotFoundError(f"Face Landmarker model missing: {ASSET}")
    if video.stat().st_size > 250 * 1024 * 1024:
        raise ValueError("B3 pilot only: choose a video smaller than 250 MB")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("OpenCV cannot open the input video")
    writer = None
    temp = output.with_name(f".{output.stem}.partial.mp4")
    counts = Counter()
    start = time.perf_counter()
    last_ms = -1
    frames_written = 0
    source_frames = 0
    source_size = 0
    out_checked = False
    temp_created_by_this_run = False
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or not 1 <= fps <= 120:
            raise RuntimeError("FPS metadata is missing or outside the B3 pilot limit")
        if w <= 0 or h <= 0 or w > 1920 or h > 1080:
            raise RuntimeError("Pilot supports valid video dimensions up to 1920 x 1080")
        output.parent.mkdir(parents=True, exist_ok=True)
        if temp.exists():
            raise FileExistsError(f"Previous incomplete output exists: {temp}; inspect before retrying")
        temp_created_by_this_run = True
        writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError("Could not open MP4 VideoWriter (mp4v codec)")

        evidence, model_sha = load_evidence(fps, ASSET)
        engine = checked_engine()  # SHA-256 verified original Kaggle assets
        guard = UncalibratedPoseGuard(engine)
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ASSET)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=2,  # Multiple detected people: return ambiguity
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as detector:
            while source_frames < args.max_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                if bgr is None or bgr.shape != (h, w, 3):
                    raise RuntimeError(f"Unexpected frame shape at index {source_frames}")
                t = source_frames / fps  # constant-FPS timestamp approximation
                ms = max(last_ms + 1, round(t * 1000))
                last_ms = ms
                rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                detection = detector.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms
                )
                faces = detection.face_landmarks
                d2 = evidence.observe(bgr, faces)
                eye_line, d2_line, perclos_line = annotation_lines(d2)
                points = None
                if len(faces) == 1 and len(faces[0]) > 400:
                    points = np.asarray([(p.x, p.y) for p in faces[0]], dtype=np.float64)
                    e1 = checked_ratio(points, LEFT_EYE)
                    e2 = checked_ratio(points, RIGHT_EYE)
                    mar = checked_ratio(points, MOUTH_OUTER, mouth=True)
                    out = guard.process(t, face_detected=True, left_ear=e1,
                                        right_ear=e2, mar=mar)
                    counts["one_face"] += 1
                else:
                    out = guard.process(t, face_detected=False)
                    counts["multiple_faces" if len(faces) > 1 else "no_usable_face"] += 1
                if out["attention_state"] != "UNABLE_TO_ASSESS":
                    raise AssertionError("Uncalibrated attention must abstain")
                if out["drowsiness_state"] != "UNKNOWN":
                    raise AssertionError("Drowsiness must abstain without calibrated head evidence")
                if out["phone_state"] != "MODEL_UNAVAILABLE":
                    raise AssertionError("No phone behavioural model should execute")

                # Draw just sparse facial landmarks. No simulated road-gaze arrows.
                if points is not None:
                    draw_oval_points(bgr, points, LEFT_EYE, (120, 220, 100))
                    draw_oval_points(bgr, points, RIGHT_EYE, (120, 220, 100))
                    draw_oval_points(bgr, points, MOUTH_OUTER, (220, 180, 75))
                eye_label = str(out.get("eye_state", "UNABLE_TO_ASSESS"))
                if eye_label not in {"OPEN", "CLOSED", "UNABLE_TO_ASSESS"}:
                    eye_label = "UNABLE_TO_ASSESS"
                counts["eye_" + eye_label] += 1
                if out.get("eye_event") in {"BLINK", "PROLONGED_CLOSURE"}:
                    counts["candidate_" + out["eye_event"].lower()] += 1

                lines = [
                    "DRIVERMONITOR | LOCAL PREVIEW",
                    "FACE: " + ("ONE VISIBLE" if points is not None else
                                "MULTIPLE - AMBIGUOUS" if len(faces) > 1 else "NOT ASSESSABLE"),
                    eye_line,
                    "MOUTH: geometric measurement only",
                    "ATTENTION: UNABLE TO ASSESS (uncalibrated)",
                    d2_line,
                    perclos_line,
                ]
                draw_text(bgr, lines, t)
                writer.write(bgr)
                frames_written += 1
                source_frames += 1
        writer.release()
        writer = None
        cap.release()
        out_probe = cv2.VideoCapture(str(temp))
        if not out_probe.isOpened():
            raise RuntimeError("Generated MP4 failed to reopen")
        try:
            source_size = temp.stat().st_size
            if source_size <= 0:
                raise RuntimeError("Generated MP4 is empty")
            out_w = int(out_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
            out_h = int(out_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out_fps = float(out_probe.get(cv2.CAP_PROP_FPS))
            if out_w != w or out_h != h or abs(out_fps - fps) > 0.5:
                raise RuntimeError("Output dimensions/FPS do not match input")
            verified_frames = 0
            while verified_frames < frames_written:
                ok, decoded = out_probe.read()
                if not ok or decoded is None:
                    break
                verified_frames += 1
            if verified_frames != frames_written:
                raise RuntimeError(f"Output decode mismatch: {verified_frames}/{frames_written}")
            if not frames_written:
                raise RuntimeError("No frames decoded from source")
            if any(ev.get("type") == "SUSTAINED_DISTRACTION" for ev in engine.events):
                raise AssertionError("Pose-related alert was emitted in an uncalibrated run")
            out_checked = True
        finally:
            out_probe.release()
        if not out_checked:
            raise RuntimeError("Output verification was incomplete")
        if output.exists():
            raise FileExistsError("Output appeared during processing; will not overwrite")
        temp.rename(output)
        report = evidence.report(file_sha(video), model_sha, file_sha(output), mp.__version__)
        if report["frames_processed"] != frames_written:
            raise RuntimeError("D2 frame count mismatch")
        with args.d2_report.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    except Exception:
        if writer is not None:
            writer.release()
        cap.release()
        # The temp file belongs to this invocation and is only removed on failure.
        # A pre-existing temp file is rejected before writing above.
        if temp_created_by_this_run and temp.exists():
            try:
                temp.unlink()
            except OSError:
                pass
        raise

    elapsed = time.perf_counter() - start
    print("=== DriverMonitor VS-B3 | GUARDED ANNOTATED VIDEO ===")
    print("Input:", video.name)
    print("Output:", output)
    print("Frames written and independently decoded:", frames_written)
    print("Resolution:", f"{w}x{h}")
    print("FPS:", f"{fps:.3f}", "(constant-FPS approximation)")
    print("Output bytes:", source_size)
    print("Processing wall time:", f"{elapsed:.2f} s")
    print("One-face frames:", counts["one_face"])
    print("Multiple-face ambiguity frames:", counts["multiple_faces"])
    print("No-face frames:", counts["no_usable_face"])
    print("Unvalidated eye-state counts:", {k: v for k, v in counts.items() if k.startswith("eye_")})
    print("Unvalidated eye-event candidates:", {k: v for k, v in counts.items() if k.startswith("candidate_")})
    print("ATTENTION: UNABLE_TO_ASSESS (no head calibration)")
    print("D2: PROVISIONAL EYE-CLOSURE CANDIDATES ONLY")
    print("PHONE: MODEL_UNAVAILABLE")
    print("YAWN ML MODEL: NOT CONNECTED (only geometric mouth cues rendered)")
    print("Output reopened and decoded: PASS")
    print("Original video, Kaggle runtime and models unchanged: PASS")
    if reported_frames > 0 and frames_written < reported_frames:
        print(f"NOTE: bounded preview ({frames_written}/{reported_frames} source frames)")
    print("VS-B3 ANNOTATED VIDEO PILOT: PASS (visualization test; not accuracy validation)")


if __name__ == "__main__":
    main()
