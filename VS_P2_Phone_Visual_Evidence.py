"""DriverMonitor P2 — optional real-video phone/hand *visual evidence* acquisition.

This is a LOCAL, offline development component; not a driving-safety model.
It is deliberately separate from the frozen B3/B4 exporters and Kaggle models.

Supported user-supplied assets (no downloads or model packaging):
  - Ultralytics YOLOv8 COCO-80 DETECTION ONNX, raw (1,84,N) or (1,N,84),
    input 640x640, class index 67 == 'cell phone'. Other ONNX layouts are
    deliberately refused, not guessed.
  - Hash-pinned P2-K01 single-phone-class raw ONNX, 5 channels.
  - MediaPipe Tasks Hand Landmarker .task (optional).
  - Existing MediaPipe Tasks Face Landmarker .task (optional, face count only).

Phone detection, hand proximity, and driver phone-use are separate claims.
Hand proximity is an unvalidated *geometry observation*, not proof of grasp.
Neither vehicle context nor a target driver's identity can be established from
these detectors, so P1 never receives fabricated in-vehicle/driver association.
P2 never emits a confirmed phone-use or driving-safety event.

Running without optional models safely reports detection as unavailable.
All frames are processed locally; only an opt-in JSON report is written.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Protocol

from VS_P1_Phone_Use_Temporal_Gate import PhoneFrameEvidence, PhoneUseTemporalGate


COCO80_CELL_PHONE_CLASS_ID = 67
TRAINED_PHONE_ONNX_SHA256 = '261fc2fbb2c69203f3a8a98dce0bceba5db06d782a8172da97a6e136fbe67ba2'
HAND_TIP_IDS = (4, 8, 12, 16, 20)


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    def __post_init__(self):
        values = (self.x1, self.y1, self.x2, self.y2, self.confidence)
        if any(not math.isfinite(x) for x in values):
            raise ValueError("Bounding box values must be finite")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Bounding box must have positive area")
        if not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")

    def to_dict(self) -> dict:
        return {"xyxy": [round(v, 2) for v in (self.x1, self.y1, self.x2, self.y2)],
                "object_score": round(self.confidence, 4)}


@dataclass(frozen=True)
class HandPoints:
    """Pixel positions of visible hand landmarks; no driver identity implied."""
    fingertips: tuple[tuple[float, float], ...]


class PhoneDetector(Protocol):
    def detect(self, frame, timestamp_s: float) -> list[Box]: ...


class HandDetector(Protocol):
    def detect(self, frame, timestamp_s: float) -> list[HandPoints]: ...


class FaceDetector(Protocol):
    def detect(self, frame, timestamp_s: float) -> int: ...


def _distance_to_rect(px: float, py: float, b: Box) -> float:
    return math.hypot(max(b.x1 - px, 0.0, px - b.x2),
                      max(b.y1 - py, 0.0, py - b.y2))


def observe_visual(phone_boxes: list[Box] | None,
                   hands: list[HandPoints] | None,
                   *, min_phone_score: float = 0.45) -> dict:
    """Convert independent detector outputs to cautious visual geometry.

    None means detector unavailable; [] means detector ran but found nothing.
    A nearby fingertip is not necessarily the driver's hand or actual phone use.
    """
    if not 0 < min_phone_score <= 1:
        raise ValueError("Invalid min_phone_score")
    if phone_boxes is None:
        return dict(status="PHONE_DETECTOR_UNAVAILABLE", phone_detected=None,
                    phone_confidence=None, hand_near_phone=None,
                    proximity_score=None, phone_boxes=[], hand_count=None)
    qualified = [b for b in phone_boxes if b.confidence >= min_phone_score]
    phones = sorted(qualified, key=lambda b: -b.confidence)
    if not phones:
        return dict(status="NO_PHONE_DETECTED", phone_detected=False,
                    phone_confidence=None, hand_near_phone=None,
                    proximity_score=None, phone_boxes=[],
                    hand_count=None if hands is None else len(hands))
    if hands is None:
        return dict(status="PHONE_VISIBLE_HAND_DETECTOR_UNAVAILABLE", phone_detected=True,
                    phone_confidence=phones[0].confidence, hand_near_phone=None,
                    proximity_score=None, phone_boxes=[p.to_dict() for p in phones],
                    hand_count=None)
    if not hands:
        return dict(status="PHONE_VISIBLE_NO_HAND_FOUND", phone_detected=True,
                    phone_confidence=phones[0].confidence, hand_near_phone=False,
                    proximity_score=None, phone_boxes=[p.to_dict() for p in phones],
                    hand_count=0)

    min_dist = math.inf
    threshold_at_best = None
    for box in phones:
        diagonal = math.hypot(box.x2 - box.x1, box.y2 - box.y1)
        # A deliberately small tolerance, relative to phone size, bounded in px.
        tolerance = max(10.0, min(35.0, 0.20 * diagonal))
        for hand in hands:
            for x, y in hand.fingertips:
                if not (math.isfinite(x) and math.isfinite(y)):
                    continue
                dist = _distance_to_rect(x, y, box)
                if dist < min_dist:
                    min_dist, threshold_at_best = dist, tolerance
    near = threshold_at_best is not None and min_dist <= threshold_at_best
    # This is a deterministic closeness measure, NOT a probability or a
    # confidence from the MediaPipe hand detector.
    proximity = (max(0.0, 1.0 - min_dist / threshold_at_best)
                 if near and threshold_at_best else None)
    return dict(status="PHONE_HAND_PROXIMITY_UNVALIDATED" if near else "PHONE_VISIBLE_HAND_FAR",
                phone_detected=True, phone_confidence=phones[0].confidence,
                hand_near_phone=bool(near), proximity_score=proximity,
                phone_boxes=[p.to_dict() for p in phones], hand_count=len(hands))


class PhoneVisualPipeline:
    """One instance PER video/session; keeps inference and P1 temporal state local."""
    def __init__(self, phone_detector: PhoneDetector | None = None,
                 hand_detector: HandDetector | None = None,
                 face_detector: FaceDetector | None = None):
        self.phone_detector = phone_detector
        self.hand_detector = hand_detector
        self.face_detector = face_detector
        self.gate = PhoneUseTemporalGate()

    def process(self, frame, timestamp_s: float) -> dict:
        if getattr(frame, "ndim", None) != 3 or frame.shape[2] != 3:
            raise ValueError("Expected decoded BGR video frame")
        phones = (self.phone_detector.detect(frame, timestamp_s)
                  if self.phone_detector is not None else None)
        hands = (self.hand_detector.detect(frame, timestamp_s)
                 if self.hand_detector is not None else None)
        face_count = (self.face_detector.detect(frame, timestamp_s)
                      if self.face_detector is not None else None)
        visual = observe_visual(phones, hands)
        # No face count alone establishes who is driving; no visual model here
        # establishes an in-vehicle scene. The next stage must supply grounded
        # evidence for those fields before any P1 candidate event is possible.
        evidence = PhoneFrameEvidence(
            timestamp_s=timestamp_s,
            phone_detector_available=self.phone_detector is not None,
            phone_detected=visual["phone_detected"],
            phone_confidence=visual["phone_confidence"],
            driver_hand_near_phone=(visual["hand_near_phone"] if visual["hand_near_phone"] is False else None),
            hand_confidence=None,
            face_count=face_count,
            driver_association_supported=False,
            in_vehicle=None,
            vehicle_motion="UNKNOWN",
        )
        gate_status = self.gate.process(evidence)
        return {
            "timestamp_s": round(timestamp_s, 6), "visual_status": visual["status"],
            "phone_visible": visual["phone_detected"],
            "phone_object_score": visual["phone_confidence"],
            "hand_near_phone_unvalidated": visual["hand_near_phone"],
            "geometric_proximity_score_not_probability": visual["proximity_score"],
            "phone_boxes": visual["phone_boxes"],
            "hands_detected": visual["hand_count"], "faces_detected": face_count,
            "driver_association": "NOT_ESTABLISHED", "in_vehicle": "UNKNOWN",
            "vehicle_motion": "UNKNOWN", "p1_status": gate_status["status"],
            "phone_use_confirmed": False,
        }

    def close(self):
        for detector in (self.phone_detector, self.hand_detector, self.face_detector):
            if detector is not None:
                close = getattr(detector, "close", None)
                if callable(close):
                    close()


def decode_yolov8_onnx_phone_output(output, frame_shape, *, input_size=640,
                                     min_score=0.45, nms_threshold=0.45,
                                     layout='coco80') -> list[Box]:
    """Strict raw YOLOv8 COCO80 or single-phone-class output decoder.

    Expects xywh CENTER boxes and 80 or 1 class scores.
    Never interpret YOLOv5 objectness or a built-in-NMS output as YOLOv8 raw.
    """
    import cv2
    import numpy as np

    arr = np.asarray(output)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Unsupported YOLO output shape: {arr.shape}")
    if layout == 'coco80':
        channels, phone_id = 84, COCO80_CELL_PHONE_CLASS_ID
    elif layout == 'phone1':
        channels, phone_id = 5, 0
    else:
        raise ValueError('Unsupported model layout')
    if arr.shape == (channels, channels):
        raise ValueError('Ambiguous YOLO output shape')
    if arr.shape[0] == channels:
        rows = arr.T
    elif arr.shape[1] == channels:
        rows = arr
    else:
        raise ValueError(f'Expected {channels}-channel raw output, got {arr.shape}')
    if len(frame_shape) < 2:
        raise ValueError("Invalid frame shape")
    h, w = int(frame_shape[0]), int(frame_shape[1])
    if h <= 0 or w <= 0:
        raise ValueError("Invalid frame dimensions")
    if not 0 < min_score <= 1 or not 0 < nms_threshold < 1:
        raise ValueError("Invalid confidence/NMS thresholds")
    ratio = min(input_size / w, input_size / h)
    new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
    pad_x = (input_size - new_w) // 2
    pad_y = (input_size - new_h) // 2
    candidates = []
    nms_boxes = []
    scores = []
    for row in rows:
        if not np.isfinite(row).all():
            continue
        s = float(row[4 + phone_id])
        if not min_score <= s <= 1.0:
            continue
        cx, cy, bw, bh = (float(x) for x in row[:4])
        if bw <= 0 or bh <= 0:
            continue
        x1 = max(0., min(float(w), (cx - bw / 2 - pad_x) / ratio))
        y1 = max(0., min(float(h), (cy - bh / 2 - pad_y) / ratio))
        x2 = max(0., min(float(w), (cx + bw / 2 - pad_x) / ratio))
        y2 = max(0., min(float(h), (cy + bh / 2 - pad_y) / ratio))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        candidate = Box(x1, y1, x2, y2, s)
        candidates.append(candidate)
        nms_boxes.append([round(x1), round(y1), max(1, round(x2 - x1)), max(1, round(y2 - y1))])
        scores.append(s)
    if not candidates:
        return []
    indices = cv2.dnn.NMSBoxes(nms_boxes, scores, min_score, nms_threshold)
    if indices is None:
        return []
    return sorted([candidates[int(i)] for i in np.asarray(indices).flatten()],
                  key=lambda b: -b.confidence)


class YOLOv8OnnxPhoneDetector:
    """Load local COCO80 or the hash-pinned P2-K01 single-class ONNX."""
    def __init__(self, model_path: Path, *, input_size: int = 640):
        import cv2
        model_path = Path(model_path)
        if not model_path.is_file() or model_path.suffix.lower() != ".onnx":
            raise FileNotFoundError("Provide an existing, reviewed YOLOv8 .onnx model")
        if input_size != 640:
            raise ValueError("Only 640x640 supported YOLOv8 raw models accepted in P2")
        self.cv2 = cv2
        self.input_size = input_size
        self.layout = (
            'phone1' if _file_sha256(model_path) in (TRAINED_PHONE_ONNX_SHA256, '547c76d540f53b8b0cc5e0a238b21a57c4105ed776592bdf537c3e261014811d')
            else 'coco80'
        )
        self.net = cv2.dnn.readNetFromONNX(str(model_path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def detect(self, frame, timestamp_s: float) -> list[Box]:
        import numpy as np
        cv2 = self.cv2
        h, w = frame.shape[:2]
        scale = min(self.input_size / w, self.input_size / h)
        new_w, new_h = round(w * scale), round(h * scale)
        left = (self.input_size - new_w) // 2
        top = (self.input_size - new_h) // 2
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        canvas[top:top + new_h, left:left + new_w] = resized
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (self.input_size, self.input_size),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        return decode_yolov8_onnx_phone_output(self.net.forward(), frame.shape,
                                                input_size=self.input_size, layout=self.layout)


class _MPVideoTask:
    def __init__(self, model_path: Path, task: str):
        import mediapipe as mp
        model_path = Path(model_path)
        if not model_path.is_file() or model_path.suffix.lower() != ".task":
            raise FileNotFoundError(f"Provide existing MediaPipe {task} .task model")
        self.mp = mp
        self._last_ms = -1
        if task == "hand":
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2)
            self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        elif task == "face":
            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=2)
            self.detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        else:
            raise ValueError("Unrecognized task")

    def _detect(self, frame, timestamp_s):
        import cv2
        import numpy as np
        if not math.isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError("Invalid timestamp")
        ms = max(self._last_ms + 1, round(timestamp_s * 1000))
        self._last_ms = ms
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        return self.detector.detect_for_video(img, ms)

    def close(self):
        self.detector.close()


class MediaPipeHandDetector(_MPVideoTask):
    def __init__(self, model_path: Path):
        super().__init__(model_path, "hand")

    def detect(self, frame, timestamp_s: float) -> list[HandPoints]:
        result = self._detect(frame, timestamp_s)
        h, w = frame.shape[:2]
        hands = []
        for landmarks in result.hand_landmarks:
            fingers = tuple((float(landmarks[i].x) * w, float(landmarks[i].y) * h)
                            for i in HAND_TIP_IDS if len(landmarks) > i)
            if fingers:
                hands.append(HandPoints(fingers))
        return hands


class MediaPipeFaceCountDetector(_MPVideoTask):
    def __init__(self, model_path: Path):
        super().__init__(model_path, "face")

    def detect(self, frame, timestamp_s: float) -> int:
        return len(self._detect(frame, timestamp_s).face_landmarks)


def run_video(video_path: Path, output_path: Path, *, phone_model=None,
              hand_model=None, face_model=None, max_frames=240) -> dict:
    """Read bounded video and write a NEW JSON-only report. No source edits."""
    import cv2

    video_path, output_path = Path(video_path), Path(output_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if video_path.suffix.lower() not in {".mp4", ".mov", ".avi"}:
        raise ValueError("Supported video extensions: MP4/MOV/AVI")
    if video_path.stat().st_size > 50 * 1024 * 1024:
        raise ValueError("50 MiB pilot upload size exceeded")
    if not 1 <= max_frames <= 240:
        raise ValueError("max_frames must be 1 to 240")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing report: {output_path}")
    if output_path.resolve() == video_path.resolve():
        raise ValueError("Output must differ from input")

    pipeline = None
    cap = None
    try:
        pipeline = PhoneVisualPipeline(
            YOLOv8OnnxPhoneDetector(phone_model) if phone_model else None,
            MediaPipeHandDetector(hand_model) if hand_model else None,
            MediaPipeFaceCountDetector(face_model) if face_model else None,
        )
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError("OpenCV could not decode input video")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or not 1 <= fps <= 120:
            raise RuntimeError("Unsupported or unknown video frame rate")
        if w <= 0 or h <= 0 or w > 1920 or h > 1080:
            raise RuntimeError("Video dimensions outside pilot range")
        rows = []
        while len(rows) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            t = len(rows) / fps  # known limitation: nominal FPS, not VFR timestamps
            rows.append(pipeline.process(frame, t))
        if not rows:
            raise RuntimeError("No video frames decoded")
        events = pipeline.gate.finalize()
        if events:
            raise AssertionError("P2 cannot emit a driver-use event without verified context")
        report = {
            "phase": "VS-P2", "evaluation": "VISUAL_EVIDENCE_ONLY_NOT_SAFETY_ASSESSMENT",
            "input_filename": video_path.name, "source_sha256": _file_sha256(video_path),
            "frames_processed": len(rows), "fps_nominal": fps,
            "resolution": [w, h], "timestamp_basis": "FRAME_INDEX_DIVIDED_BY_NOMINAL_FPS",
            "phone_detector_loaded": bool(phone_model),
            "hand_detector_loaded": bool(hand_model), "face_detector_loaded": bool(face_model),
            "visual_status_counts": dict(Counter(r["visual_status"] for r in rows)),
            "phone_use_confirmed": False, "candidate_events": events,
            "in_vehicle_and_driver_identity": "NOT_ESTABLISHED",
            "limitations": [
                "A detected phone does not establish phone-use behaviour.",
                "Near hand landmarks do not establish grasp, driver identity or vehicle motion.",
                "No automatic in-vehicle context or driver association is implemented.",
                "ONNX model provenance and distribution rights must be independently reviewed.",
                "All scores and positions are unvalidated for safety decisions.",
                "Frames use nominal-FPS timestamps; variable frame rate not handled.",
            ],
            "frames": rows,
        }
    finally:
        if cap is not None:
            cap.release()
        if pipeline is not None:
            pipeline.close()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create avoids overwriting earlier evidence.
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(piece)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="DriverMonitor P2 offline visual phone evidence (not driver-use detection)")
    parser.add_argument("--video", type=Path, required=True, help="Existing permitted local MP4/AVI/MOV")
    parser.add_argument("--report", type=Path, required=True, help="New JSON report; will never overwrite")
    parser.add_argument("--phone-model", type=Path, help="Existing COCO80 or hash-pinned P2-K01 raw ONNX model")
    parser.add_argument("--hand-model", type=Path, help="Optional existing MediaPipe Hand Landmarker .task")
    parser.add_argument("--face-model", type=Path, help="Optional existing MediaPipe Face Landmarker .task")
    parser.add_argument("--max-frames", type=int, default=240)
    args = parser.parse_args()
    result = run_video(args.video, args.report, phone_model=args.phone_model,
                       hand_model=args.hand_model, face_model=args.face_model,
                       max_frames=args.max_frames)
    print("P2 LOCAL VISUAL EVIDENCE: PASS")
    print("Frames:", result["frames_processed"])
    print("Phone model loaded:", result["phone_detector_loaded"])
    print("Hand model loaded:", result["hand_detector_loaded"])
    print("Visual observations:", result["visual_status_counts"])
    print("Phone-use classification: NOT ESTABLISHED")
    print("Report:", args.report)


if __name__ == "__main__":
    main()
