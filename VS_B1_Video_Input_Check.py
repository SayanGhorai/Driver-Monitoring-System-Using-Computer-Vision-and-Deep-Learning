"""DriverMonitor VS-B1: local video readability and metadata smoke check.

Usage:
    python VS_B1_Video_Input_Check.py --self-test
    python VS_B1_Video_Input_Check.py --video "E:\\path\\sample.mp4"

No model loading, network access, or persistent output files.
"""
from __future__ import annotations

import argparse
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np

ALLOWED_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def probe_video(path: Path, *, synthetic: bool = False) -> None:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError(f"Unsupported video file extension: {path.suffix}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open the video. Check its codec and file integrity.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        codec_num = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((codec_num >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")
        if width <= 0 or height <= 0:
            raise RuntimeError("Decoder did not provide valid video dimensions.")
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("Decoder did not provide a valid positive frame rate.")

        checked = 0
        limit = 60  # small, bounded sample only; never load the full video
        while checked < limit:
            success, frame = cap.read()
            if not success:
                break
            if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
                raise RuntimeError(f"Invalid decoded frame at index {checked}.")
            if frame.shape[:2] != (height, width):
                raise RuntimeError(f"Decoded frame dimensions changed at index {checked}.")
            checked += 1
        if checked == 0:
            raise RuntimeError("Video was opened, but not a single frame could be decoded.")
    finally:
        cap.release()

    estimated_duration = (reported_frames / fps) if reported_frames > 0 else None
    print("=== DriverMonitor VS-B1 | VIDEO INPUT CHECK ===")
    print("Input type:", "SYNTHETIC CODEC FIXTURE" if synthetic else "LOCAL VIDEO FILE")
    print("File:", path.name)
    print("File bytes:", path.stat().st_size)
    print("Dimensions:", f"{width}x{height}")
    print("Reported FPS:", round(fps, 3))
    print("Reported frames:", reported_frames if reported_frames > 0 else "UNKNOWN")
    print("Estimated duration (metadata):", f"{estimated_duration:.2f} s" if estimated_duration is not None else "UNKNOWN")
    print("Codec:", codec or "UNKNOWN")
    print("Frames actually decoded:", checked)
    if estimated_duration is not None and estimated_duration < 60:
        print("NOTE: Shorter than the runtime's 60 s drowsiness-history requirement.")
    if synthetic:
        print("NOTE: Synthetic footage checks codec and decoding only; it is not driver-video validation.")
    print("VS-B1 VIDEO INPUT CHECK: PASS")


def synthetic_codec_test() -> None:
    # The fixture is created temporarily beside this script (on the project's drive),
    # and is removed automatically. Nothing is saved to the Kaggle runtime or backup.
    with tempfile.TemporaryDirectory(prefix="vs_b1_test_", dir=Path(__file__).resolve().parent) as tmp:
        target = Path(tmp) / "synthetic_codec_fixture.avi"
        size = (96, 64)
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"MJPG"), 15, size)
        if not writer.isOpened():
            raise RuntimeError("Unable to create temporary AVI/MJPEG test fixture.")
        try:
            for i in range(45):
                image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
                cv2.rectangle(image, (i % 65, 12), (i % 65 + 20, 40), (200, 200, 200), -1)
                writer.write(image)
        finally:
            writer.release()
        probe_video(target, synthetic=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="DriverMonitor video input decoder check (read-only for real files).")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--self-test", action="store_true", help="Create and discard a temporary synthetic video to test decoding")
    choice.add_argument("--video", type=Path, help="Path of an existing local video to inspect without modifying it")
    args = parser.parse_args()
    if args.self_test:
        synthetic_codec_test()
    else:
        probe_video(args.video)


if __name__ == "__main__":
    main()
