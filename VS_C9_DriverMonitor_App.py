"""C9 local phone, D2 eye-closure and Y3 yawning candidate integration."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
import threading
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = APP_DIR / "kaggle_runtime"
MAX_UPLOAD_MIB = 50
MAX_FRAMES = 240
SUPPORTED_SUFFIXES = {".mp4", ".avi", ".mov"}
B3_SCRIPT = APP_DIR / "VS_C7_Annotated_Video.py"
D2_CONFIG = APP_DIR / "Kaggle dataset" / "DriverMonitor_D2_Drowsiness_Final_Handoff" / "D2_Drowsiness_Runtime_Config.json"
B4_SCRIPT = APP_DIR / "VS_B4_Export_Events_And_Summary.py"
PHONE_SCRIPT = APP_DIR / "VS_P2_K20_Phone_Overlay.py"
Y3_SCRIPT = APP_DIR / "VS_Y4_6_Yawning_App_Adapter.py"
Y3_PRIVATE = APP_DIR.parent / "Y3_Runtime_Private"
PHONE_PYTHON = APP_DIR.parent / "_phone_export_env" / "Scripts" / "python.exe"
HAND_SCRIPT = APP_DIR / "VS_P2_K20_Hand_Worker.py"
HAND_MODEL = APP_DIR.parent / "Dataset" / "hand_landmarker.task"
PHONE_MODEL = APP_DIR / "Kaggle dataset" / "DriverMonitor_Phone_P2_K12_Handoff" / "best.pt"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def get_metadata(source: bytes, suffix: str) -> dict:
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError("Only MP4, AVI or MOV videos are supported.")
    if not source:
        raise ValueError("The uploaded file is empty.")
    if len(source) > MAX_UPLOAD_MIB * 1024 * 1024:
        raise ValueError(f"The video exceeds the {MAX_UPLOAD_MIB} MiB pilot limit.")

    with tempfile.TemporaryDirectory(prefix="dm_c4_probe_", dir=APP_DIR) as tmp:
        p = Path(tmp) / ("probe" + suffix)
        p.write_bytes(source)
        cap = cv2.VideoCapture(str(p))
        try:
            if not cap.isOpened():
                raise ValueError("The video cannot be opened by OpenCV.")
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not (0 < width <= 1920 and 0 < height <= 1080):
                raise ValueError("Video dimensions are outside the current pilot range (up to 1920x1080).")
            if not math.isfinite(fps) or not 1 <= fps <= 120:
                raise ValueError("Invalid frame rate for the current pilot.")
            decoded = 0
            for _ in range(12):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                decoded += 1
            if not decoded:
                raise ValueError("The video opened but no frames were decoded.")
            return {
                "width": width, "height": height, "fps": fps,
                "frames_reported": frames,
                "duration_s": frames / fps if frames > 0 else None,
                "frames_probed": decoded,
            }
        finally:
            cap.release()


def check_software() -> tuple[bool, list[str]]:
    required = [
        Y3_SCRIPT, APP_DIR / "VS_Y4_5_Yawning_Video_Runtime.py", APP_DIR / "VS_Y4_3_Yawning_Runtime.py",
        Y3_PRIVATE / "models" / "LR_COMBINED.joblib", Y3_PRIVATE / "config" / "Y3_Runtime_Spec.json",
        D2_CONFIG, APP_DIR / "VS_D2_05_C7_Evidence.py",
        APP_DIR / "VS_D2_02_Drowsiness_Runtime.py", APP_DIR / "VS_D2_04_Eye_Geometry_Adapter.py",
        B3_SCRIPT, B4_SCRIPT, PHONE_SCRIPT, PHONE_PYTHON, PHONE_MODEL, HAND_SCRIPT, HAND_MODEL,
        APP_DIR / "VS_P2_K19_Hand_Temporal_Pilot.py", APP_DIR / "VS_P2_Phone_Visual_Evidence.py", APP_DIR / "VS_P1_Phone_Use_Temporal_Gate.py",
        RUNTIME_DIR / "runtime_asset_manifest.json", RUNTIME_DIR / "configs" / "event_policy.json",
        APP_DIR / "VS_B2_4_Guarded_Engine_Integration_Pilot.py",
        APP_DIR / "VS_B2_5_Guarded_Pose_Abstention_Test.py",
        APP_DIR / "VS_B2_Face_Feature_Pilot.py",
        RUNTIME_DIR / "engine.py",
        RUNTIME_DIR / "models" / "face_landmarker.task",
        RUNTIME_DIR / "models" / "yawn_model.joblib",
        RUNTIME_DIR / "models" / "drowsiness_baseline.joblib",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    return not missing, missing


def subprocess_checked(argv: list[str], timeout: int = 120) -> None:
    """Execute only vetted project scripts with no shell, under a time budget."""
    try:
        result = subprocess.run(
            argv, cwd=str(APP_DIR), capture_output=True, text=True,
            timeout=timeout, check=False, shell=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Analysis stopped because a step exceeded {timeout} seconds.") from exc
    if result.returncode != 0:
        tail = "\n".join((result.stdout + "\n" + result.stderr).splitlines()[-12:])
        raise RuntimeError(f"Local analysis failed (exit {result.returncode}):\n{tail[-2400:]}")


def decode_count(mp4_path: Path, expected_max: int) -> int:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError("Annotated output could not be opened.")
    count = 0
    try:
        while count <= expected_max:
            ok, frame = cap.read()
            if not ok:
                break
            if frame is None:
                raise RuntimeError("Blank decoded frame encountered.")
            count += 1
    finally:
        cap.release()
    return count


def make_annotated_previews(mp4_path: Path, count: int, fps: float) -> list[dict]:
    """Provide still-frame fallback if the browser cannot decode mp4v in an MP4 container.

    The preview images are not independently labeled ground truth and are generated
    only from the already verified annotated file, not from the source.
    """
    if count <= 0:
        raise RuntimeError("No annotated frames available for preview")
    indexes = sorted(set([0, count // 2, count - 1]))
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError("Cannot reopen annotated video for still-frame previews")
    previews = []
    try:
        for idx in indexes:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"Could not decode annotated preview frame {idx}")
            ok_jpeg, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok_jpeg:
                raise RuntimeError(f"Could not encode annotated preview frame {idx}")
            previews.append({
                "frame_index": idx,
                "time_s": round(idx / fps, 2),
                "image": jpeg.tobytes(),
            })
    finally:
        cap.release()
    return previews


def verify_d2(d2, digest, total, pre_phone_sha=None):
    if (d2.get("source_video_sha256") != digest or d2.get("frames_processed") != total
            or d2.get("threshold") != .135 or d2.get("safety_assessment") is not False
            or d2.get("physiological_drowsiness_validated") is not False
            or len(d2.get("rows", [])) != total
            or (pre_phone_sha is not None and d2.get("pre_phone_annotated_sha256") != pre_phone_sha)):
        raise RuntimeError("D2 report linkage or count mismatch")
    fps = float(d2["fps"])
    if not math.isfinite(fps) or fps <= 0:
        raise RuntimeError("D2 FPS invalid")
    if any(r["frame_idx"] != i or abs(r["timestamp_s"]-i/fps)>1e-6 or r["safety_assessment"] is not False
           for i,r in enumerate(d2["rows"])):
        raise RuntimeError("D2 timeline verification failed")
    if sum(d2["eye_state_counts"].values()) != total or d2["long_candidates"] > d2["prolonged_candidates"] or len(d2["events"]) != d2["prolonged_candidates"]:
        raise RuntimeError("D2 aggregate mismatch")


def analyze_upload(source: bytes, suffix: str) -> dict:
    ready, missing = check_software()
    if not ready:
        raise RuntimeError("Required existing VS-B scripts or trusted runtime are missing: " + ", ".join(missing))

    with tempfile.TemporaryDirectory(prefix="dm_c4_run_", dir=APP_DIR) as tmp:
        tmp_dir = Path(tmp)
        # Every Streamlit analysis uses a new temporary directory so it cannot
        # overwrite any prior B3/B4 output under drivermonitor_app/outputs.
        video = tmp_dir / ("uploaded_video" + suffix)
        video.write_bytes(source)
        out_dir = tmp_dir / "results"
        annotated = out_dir / "uploaded_video_annotated.mp4"
        d2_file = out_dir / "d2_eye_evidence.json"
        subprocess_checked([
            sys.executable, str(B3_SCRIPT), "--video", str(video),
            "--output", str(annotated), "--max-frames", str(MAX_FRAMES),
            "--d2-report", str(d2_file),
        ])
        subprocess_checked([
            sys.executable, str(B4_SCRIPT), "--video", str(video),
            "--output-dir", str(out_dir), "--max-frames", str(MAX_FRAMES),
        ])

        timeline = out_dir / "uploaded_video_timeline.csv"
        events = out_dir / "uploaded_video_events.csv"
        summary_file = out_dir / "uploaded_video_summary.json"
        manifest_file = out_dir / "uploaded_video_export_manifest.json"
        for p in [annotated, timeline, events, summary_file, manifest_file]:
            if not p.is_file() or not p.stat().st_size:
                raise RuntimeError(f"Analysis output missing or empty: {p.name}")
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        digest = sha256(source)
        if summary.get("input_sha256") != digest or manifest.get("source_video_sha256") != digest:
            raise RuntimeError("Source video integrity mismatch.")

        paths = {"timeline": timeline, "events": events, "summary": summary_file}
        for name, p in paths.items():
            details = manifest.get("outputs", {}).get(name, {})
            data = p.read_bytes()
            if details.get("sha256") != sha256(data) or details.get("bytes") != len(data):
                raise RuntimeError(f"Verified output hash/size mismatch: {name}")
        with timeline.open(newline="", encoding="utf-8") as f:
            timeline_rows = list(csv.DictReader(f))
        with events.open(newline="", encoding="utf-8") as f:
            event_rows = list(csv.DictReader(f))
        total = summary.get("frames_processed")
        if not isinstance(total, int) or not 1 <= total <= MAX_FRAMES:
            raise RuntimeError("Invalid processed frame count in summary.")
        if len(timeline_rows) != total:
            raise RuntimeError("Timeline row count differs from summary.")
        rendered_count = decode_count(annotated, MAX_FRAMES)
        if rendered_count != total:
            raise RuntimeError(f"Annotated-frame mismatch: {rendered_count} vs {total}")
        if len(event_rows) != summary.get("candidate_event_total"):
            raise RuntimeError("Event-row count differs from summary.")
        if summary.get("capability_status", {}).get("phone_use") != "MODEL_UNAVAILABLE":
            raise RuntimeError("Unexpected phone-use prediction in guarded analysis.")
        if summary.get("capability_status", {}).get("attention") != "UNABLE_TO_ASSESS_UNCALIBRATED_HEAD_POSE":
            raise RuntimeError("Uncalibrated attention output must remain unavailable.")

        # The per-run temporary folder is deleted when leaving this block;
        # retain the small results in Streamlit session memory for future C3/C4.
        d2 = json.loads(d2_file.read_bytes())
        verify_d2(d2, digest, rendered_count, sha256(annotated.read_bytes()))
        combined = out_dir / "combined_phone_h264.mp4"
        phone_file = out_dir / "phone_object_report.json"
        subprocess_checked([
            str(PHONE_PYTHON), str(PHONE_SCRIPT), "--video", str(video),
            "--annotated", str(annotated), "--output", str(combined),
            "--report", str(phone_file), "--model", str(PHONE_MODEL),
            "--frames", str(rendered_count), "--hand-model", str(HAND_MODEL),
            "--hand-python", sys.executable,
        ], timeout=240)
        phone_bytes = phone_file.read_bytes()
        phone = json.loads(phone_bytes)
        annotated_bytes = combined.read_bytes()
        if (phone.get("source_video_sha256") != digest or
                phone.get("annotated_video_sha256") != sha256(annotated_bytes) or
                phone.get("source_frames") != rendered_count or
                phone.get("phone_use_confirmed") is not False or
                phone.get("hand_proximity") != "EXPERIMENTAL_VISUAL_EVIDENCE" or
                not 0 <= phone["sustained_visual_frames"] <= phone["near_hand_frames"] <= phone["frames_with_candidates"] <= phone["sampled_frames"] or
                decode_count(combined, MAX_FRAMES) != rendered_count):
            raise RuntimeError("Phone overlay/report verification failed.")
        d2["final_annotated_sha256"] = sha256(annotated_bytes)
        d2_bytes = json.dumps(d2, indent=2, allow_nan=False).encode("utf-8")
        yawning_video = out_dir / "combined_y3_h264.mp4"
        yawning_file = out_dir / "y3_yawning_report.json"
        subprocess_checked([
            sys.executable, "-B", str(Y3_SCRIPT), "--video", str(video),
            "--base", str(combined), "--output", str(yawning_video),
            "--report", str(yawning_file), "--phone-python", str(PHONE_PYTHON),
            "--frames", str(rendered_count), "--fps", str(phone["source_fps"]),
        ], timeout=120)
        yawning_bytes = yawning_video.read_bytes()
        yawning_report_bytes = yawning_file.read_bytes()
        y3 = json.loads(yawning_report_bytes)
        verify_y3(y3, digest, annotated_bytes, yawning_bytes, rendered_count, float(phone["source_fps"]))
        if decode_count(yawning_video, MAX_FRAMES) != rendered_count:
            raise RuntimeError("Y3 annotated-frame mismatch")
        if len(annotated_bytes) + len(yawning_bytes) > 100 * 1024 * 1024:
            raise RuntimeError("Combined annotated videos exceed the 100 MiB pilot budget")
        previews = make_annotated_previews(
            yawning_video, rendered_count, float(summary.get("fps_reported", 0.0))
        )
        if len(annotated_bytes) > 100 * 1024 * 1024:
            raise RuntimeError("Annotated output exceeds the 100 MiB pilot limit.")
        return {
            "video_sha256": digest,
            "summary": summary,
            "annotated_mp4": annotated_bytes,
            "yawning_annotated_mp4": yawning_bytes,
            "yawning_report_json": yawning_report_bytes,
            "yawning_report": y3,
            "phone_report_json": phone_bytes,
            "d2_report_json": d2_bytes,
            "d2_report": d2,
            "phone_report": phone,
            "timeline_csv": timeline.read_bytes(),
            "events_csv": events.read_bytes(),
            "summary_json": summary_file.read_bytes(),
            "source_manifest_json": manifest_file.read_bytes(),
            "event_counts": dict(Counter(row["event_type"] for row in event_rows)),
            "annotated_frames_verified": rendered_count,
            "annotated_previews": previews,
        }


def verify_y3(y3, digest, base, annotated, total, fps):
    if (y3.get("source_video_sha256") != digest or y3.get("base_annotated_sha256") != sha256(base)
            or y3.get("yawning_annotated_sha256") != sha256(annotated)
            or y3.get("source_frames") != total or y3.get("overlay_frames") != total
            or abs(float(y3["source_fps"]) - fps) > 1e-6
            or y3.get("model_sha256") != "6180dafc98286486daf6a16b9d048371580b88141d2a743cc0bed698d2891ed2"
            or y3.get("event_fusion_applied") is not False or y3.get("safety_assessment") is not False
            or y3.get("deployment_approved") is not False):
        raise RuntimeError("Y3 video/report linkage mismatch")
    rows = y3["rows"]
    indices = [r["frame_index"] for r in rows]
    if (len(rows) != y3["observations"] or indices != sorted(set(indices))
            or any(not 0 <= i < total for i in indices)
            or sum(r["temporal_valid"] for r in rows) != y3["valid_temporal_observations"]
            or sum(r["geometry_valid"] for r in rows) != y3["valid_geometry_observations"]
            or any(abs(r["timestamp_s"]-r["frame_index"]/fps)>1e-6 for r in rows)
            or any(r["temporal_valid"] and (not r["geometry_valid"] or r["ml_score"] is None or not 0 <= r["ml_score"] <= 1 or r["mar"] is None) for r in rows)
            or any(not r["temporal_valid"] and (r["ml_score"] is not None or r["mar"] is not None) for r in rows)):
        raise RuntimeError("Y3 sample timeline mismatch")
    if not y3["valid_temporal_observations"] and (y3["ml_events"] or y3["mar_events"]):
        raise RuntimeError("Y3 events without assessable evidence")


def build_verified_export_zip(result: dict) -> tuple[bytes, dict]:
    """Create and verify an in-memory, download-only archive of current pilot results.

    Never includes raw source footage, secrets, or the original trained models.
    """
    known = {
        "uploaded_video_annotated.mp4": result["annotated_mp4"],
        "uploaded_video_timeline.csv": result["timeline_csv"],
        "uploaded_video_events.csv": result["events_csv"],
        "uploaded_video_summary.json": result["summary_json"],
        "uploaded_video_export_manifest.json": result["source_manifest_json"],
        "phone_object_report.json": result["phone_report_json"],
        "d2_eye_evidence.json": result["d2_report_json"],
        "combined_y3_annotated.mp4": result["yawning_annotated_mp4"],
        "y3_yawning_report.json": result["yawning_report_json"],
    }
    report = json.loads(known["uploaded_video_summary.json"].decode("utf-8"))
    source_manifest = json.loads(known["uploaded_video_export_manifest.json"].decode("utf-8"))
    if report.get("input_sha256") != result["video_sha256"]:
        raise RuntimeError("Archive input fingerprint mismatch")
    if source_manifest.get("source_video_sha256") != result["video_sha256"]:
        raise RuntimeError("Archive source manifest mismatch")
    for key, fname in (
        ("timeline", "uploaded_video_timeline.csv"),
        ("events", "uploaded_video_events.csv"),
        ("summary", "uploaded_video_summary.json"),
    ):
        reference = source_manifest.get("outputs", {}).get(key, {})
        payload = known[fname]
        if reference.get("bytes") != len(payload) or reference.get("sha256") != sha256(payload):
            raise RuntimeError("Source report integrity mismatch: " + key)
    if len(known["uploaded_video_annotated.mp4"]) > 100 * 1024 * 1024:
        raise RuntimeError("Annotated video exceeds current download size budget")
    phone_report = json.loads(known["phone_object_report.json"])
    if (phone_report.get("source_video_sha256") != result["video_sha256"] or
            phone_report.get("annotated_video_sha256") != sha256(known["uploaded_video_annotated.mp4"])):
        raise RuntimeError("Phone report linkage mismatch")
    d2 = json.loads(known["d2_eye_evidence.json"])
    verify_d2(d2, result["video_sha256"], report["frames_processed"])
    if d2.get("final_annotated_sha256") != sha256(known["uploaded_video_annotated.mp4"]):
        raise RuntimeError("D2 final video linkage mismatch")
    y3 = json.loads(known["y3_yawning_report.json"])
    verify_y3(y3, result["video_sha256"], known["uploaded_video_annotated.mp4"],
              known["combined_y3_annotated.mp4"], report["frames_processed"], float(phone_report["source_fps"]))
    recorded = {
        filename: {"sha256": sha256(payload), "bytes": len(payload)}
        for filename, payload in known.items()
    }
    package_manifest = {
        "project": "DriverMonitor", "stage": "VS-C9-LOCAL-PHONE-D2-Y3",
        "classification": "TECHNICAL_PREVIEW_ONLY_UNVALIDATED_CANDIDATES",
        "source_video_sha256": result["video_sha256"],
        "original_video_included": False,
        "saved_models_included": False,
        "capability_status": {**report.get("capability_status", {}), "phone_object_detection": "EXPERIMENTAL_CANDIDATES", "hand_phone_proximity": "EXPERIMENTAL_VISUAL_EVIDENCE", "d2_eye_closure": "PROVISIONAL_CANDIDATES", "d2_perclos": d2["perclos_status"], "y3_yawning": "EXPERIMENTAL_ML_CANDIDATES", "y3_assessability": y3["analysis_status"]},
        "files": recorded,
    }
    manifest_bytes = (json.dumps(package_manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for filename, payload in {**known, "VS_C9_download_manifest.json": manifest_bytes}.items():
            entry = zipfile.ZipInfo(filename, date_time=(2026, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(entry, payload)
    packed = archive.getvalue()
    with zipfile.ZipFile(io.BytesIO(packed), mode="r") as verified:
        names = verified.namelist()
        if set(names) != set(known) | {"VS_C9_download_manifest.json"}:
            raise RuntimeError("Archive file list mismatch")
        if verified.testzip() is not None:
            raise RuntimeError("Archive ZIP CRC verification failed")
        if verified.read("VS_C9_download_manifest.json") != manifest_bytes:
            raise RuntimeError("Package manifest round-trip mismatch")
        for filename, payload in known.items():
            if verified.read(filename) != payload:
                raise RuntimeError("Archive member differs: " + filename)
    return packed, package_manifest


@st.cache_resource
def _shared_analysis_gate():
    return threading.BoundedSemaphore(1)


def run_guarded_analysis(source, suffix):
    gate = _shared_analysis_gate()
    if not gate.acquire(blocking=False):
        raise RuntimeError("Demo busy. Retry after the other analysis completes.")
    try:
        result = analyze_upload(source, suffix)
        result["report_zip"], result["report_zip_manifest"] = build_verified_export_zip(result)
        return result
    finally:
        gate.release()


def main():
    st.set_page_config(page_title="DriverMonitor | VS-C9", page_icon="🚘", layout="wide")
    mode = st.sidebar.radio("Analysis mode", ["Quick combined (C9)", "Extended D2 (60–90 s)"], key="c9_mode")
    if mode == "Extended D2 (60–90 s)":
        st.session_state.pop("c9_result", None)
        from VS_D2_07_Extended import extended_ui
        extended_ui(_shared_analysis_gate())
        return
    st.session_state.pop("c8_result", None)
    st.title("DriverMonitor")
    st.caption("Recorded-video prototype · C9 phone, D2 eye closure and Y3 yawning evidence")
    st.info(
        "This local pilot processes at most 240 frames using the previously verified "
        "VS-B3/VS-B4 pipelines. It is not a driver-safety assessment or accuracy benchmark."
    )

    if "c9_upload_generation" not in st.session_state:
        st.session_state["c9_upload_generation"] = 0

    with st.sidebar:
        st.header("Project status")
        st.write("**Current milestone:** VS-C9 · Phone, D2 and Y3 yawning evidence")
        st.divider()
        st.write("**Explicit reset controls**")
        st.caption("Resetting does not delete or alter any saved source/model files.")
        if st.button("Clear analysis results (keep uploaded video)", use_container_width=True):
            st.session_state.pop("c9_result", None)
            st.rerun()
        if st.button("Reset uploaded video and results", use_container_width=True):
            st.session_state.pop("c9_result", None)
            st.session_state.pop("c9_result_hash", None)
            st.session_state["c9_upload_generation"] += 1
            st.rerun()
        ok, missing = check_software()
        if ok:
            st.success("Local inference tools and trusted runtime are present")
        else:
            st.error("Missing: " + ", ".join(missing))
        st.caption("No Kaggle re-training, external upload, or permanent local result files.")

    st.subheader("1. Upload prerecorded video")
    video = st.file_uploader(
        "Upload MP4, AVI or MOV (50 MiB pilot limit)",
        type=["mp4", "avi", "mov"], max_upload_size=MAX_UPLOAD_MIB,
        accept_multiple_files=False,
        key=f"c9_uploader_{st.session_state['c9_upload_generation']}",
    )
    if video is None:
        st.session_state.pop("c9_result", None)
        st.session_state.pop("c9_result_hash", None)
        st.caption("Upload a video to inspect it and optionally run a bounded analysis.")
    else:
        suffix = Path(video.name).suffix.lower()
        source_bytes = video.getvalue()
        try:
            metadata = get_metadata(source_bytes, suffix)
        except (ValueError, OSError, cv2.error) as exc:
            st.error(f"Upload validation failed: {exc}")
            st.stop()
        video_hash = sha256(source_bytes)
        if st.session_state.get("c9_result_hash") != video_hash:
            st.session_state.pop("c9_result", None)
            st.session_state["c9_result_hash"] = video_hash

        st.success("Video metadata and quick decode check: PASS")
        st.subheader("2. Video metadata and original preview")
        columns = st.columns(4)
        columns[0].metric("Resolution", f"{metadata['width']} × {metadata['height']}")
        columns[1].metric("Frame rate", f"{metadata['fps']:.2f} FPS")
        columns[2].metric("Duration (estimated)",
                          f"{metadata['duration_s']:.1f} s" if metadata['duration_s'] is not None else "Unknown")
        columns[3].metric("Size", f"{len(source_bytes) / 1024**2:.2f} MiB")
        if suffix == ".mp4":
            st.video(source_bytes, format="video/mp4")
        else:
            st.caption("OpenCV decodes this upload; browser playback depends on the source codec.")
        if metadata["duration_s"] is not None and metadata["duration_s"] < 60:
            st.warning("Less than 60 seconds: PERCLOS unavailable; short eye-closure candidates can still be assessed.")

        st.subheader("3. Run guarded analysis")
        st.caption(
            "The pilot processes only the first 240 frames using constant-FPS timestamps. "
            "It may process less than the entire uploaded video."
        )
        if st.button("Analyze up to 240 frames", type="primary", disabled=not ok):
            st.session_state.pop("c9_result", None)  # never display a prior result after a failed rerun
            with st.spinner("Running local MediaPipe + guarded event pipeline …"):
                try:
                    result = run_guarded_analysis(source_bytes, suffix)
                except (OSError, ValueError, RuntimeError, AssertionError, KeyError) as exc:
                    st.error(str(exc))
                else:
                    st.session_state["c9_result"] = result
                    st.success("Guarded analysis and independent output verification: PASS")

        result = st.session_state.get("c9_result")
        if result is not None and result.get("video_sha256") == video_hash:
            st.subheader("4. Analysis verification")
            summary = result["summary"]
            a, b, c = st.columns(3)
            a.metric("Frames processed", summary["frames_processed"])
            b.metric("One-face frames", summary.get("face_status_counts", {}).get("ONE_FACE", 0))
            c.metric("Candidate events (unvalidated)", summary.get("candidate_event_total", 0))
            st.success(f"Annotated MP4 independently decoded: {result['annotated_frames_verified']} frames")
            st.caption("Candidate event types: " +
                       (", ".join(f"{name}: {count}" for name, count in result["event_counts"].items())
                        if result["event_counts"] else "None"))
            st.write("**Current capability restrictions**")
            st.table([
                {"Capability": "Eye / blink", "Status": "D2 provisional EAR; blink counting not reported"},
                {"Capability": "Yawning", "Status": "Y3 trained ML candidates; separate MAR baseline; see evidence below"},
                {"Capability": "Head orientation / attention", "Status": "UNABLE_TO_ASSESS (uncalibrated)"},
                {"Capability": "Temporal drowsiness", "Status": "D2 eye-closure candidates only; physiological drowsiness not assessed"},
                {"Capability": "Sustained distraction", "Status": "UNABLE_TO_ASSESS"},
                {"Capability": "Phone objects", "Status": "YOLO26s experimental candidates"},
                {"Capability": "Phone use", "Status": "Not assessed; driver context/association unknown"},
            ])

            st.subheader("5. Annotated video playback")
            st.caption(
                "Annotated clip only (first 240 frames maximum). Visual cues and event candidates "
                "are provisional; no physiological drowsiness, road-gaze or confirmed phone-use predictions are made."
            )
            st.video(result["yawning_annotated_mp4"], format="video/mp4")
            st.caption("The original phone/D2/legacy overlay is preserved above the separate Y3 strip. Legacy MAR labels are not Y3 ML predictions.")
            y3 = result["yawning_report"]
            st.subheader("Y3 — Trained yawning evidence")
            ya, yb, yc = st.columns(3)
            ya.metric("ML yawning candidates", len(y3["ml_events"]) if y3["valid_temporal_observations"] else "Unavailable")
            yb.metric("Separate MAR candidates", len(y3["mar_events"]) if y3["valid_temporal_observations"] else "Unavailable")
            yc.metric("Temporal coverage", f'{y3["temporal_coverage"]:.1%}')
            st.write("Assessment status: " + y3["analysis_status"].replace("_", " "))
            if y3["quality_flags"]:
                st.warning(", ".join(y3["quality_flags"]))
            st.caption("LR_COMBINED · uncalibrated score ≥0.90 for ≥1.0 s; MAR baseline ≥0.25 for ≥1.5 s. No fusion. Missing evidence is unknown; zero candidates does not establish absence of yawning or safe driving.")
            if y3["ml_events"]:
                st.write("**ML candidate timeline**")
                st.dataframe(y3["ml_events"], hide_index=True, use_container_width=True)
            if y3["mar_events"]:
                with st.expander("Separate MAR baseline events"):
                    st.dataframe(y3["mar_events"], hide_index=True, use_container_width=True)
            if y3["rows"]:
                with st.expander("Y3 sampled evidence (unavailable scores remain blank)"):
                    st.dataframe(y3["rows"], hide_index=True, use_container_width=True)
            d2 = result["d2_report"]
            st.subheader("D2 — Eye-closure evidence")
            x, y, z = st.columns(3)
            x.metric("Prolonged candidates (>=0.5 s)", d2["prolonged_candidates"])
            y.metric("Long candidates (>=1.5 s, subset)", d2["long_candidates"])
            z.metric("Unknown eye-state frames", d2["eye_state_counts"]["UNKNOWN"])
            st.write("PERCLOS proxy: " + d2["perclos_status"].replace("_", " "))
            if d2["perclos_last_fraction"] is not None:
                st.write(f'Last 60-second closure fraction: {d2["perclos_last_fraction"]:.1%} (coverage {d2["perclos_last_coverage"]:.1%})')
            else:
                st.caption("Requires a full 60-second window and >=60% valid observations. The 240-frame cap usually prevents this.")
            st.warning("Provisional geometry-based evidence only. Eye visibility, scene-cut heuristic, driver identity/association and physiological fatigue are not independently validated. Zero candidates does not mean safe driving.")
            if d2["events"]:
                st.dataframe(d2["events"], hide_index=True, use_container_width=True)
            import pandas as pd
            d2_df = pd.DataFrame(d2["rows"])
            d2_df["mean_ear"] = pd.to_numeric(d2_df["mean_ear"], errors="coerce")
            st.line_chart(d2_df, x="timestamp_s", y="mean_ear")
            with st.expander("D2 frame evidence"):
                st.dataframe(d2_df, hide_index=True, use_container_width=True)
            phone = result["phone_report"]
            st.subheader("Mobile phone object observations")
            p1, p2, p3 = st.columns(3)
            p1.metric("Phone-sampled frames", phone["sampled_frames"])
            p2.metric("Frames with candidates", phone["frames_with_candidates"])
            p3.metric("Mean phone prediction", f'{phone["mean_prediction_ms"]:.1f} ms')
            q1, q2, q3 = st.columns(3)
            q1.metric("Hand-supported frames", phone["near_hand_frames"])
            q2.metric("Sustained visual candidate frames", phone["sustained_visual_frames"])
            q3.metric("Hand not visible / unassessed", phone["phone_frames_hand_unassessed"])
            st.caption(f'Mean hand inference: {phone["mean_hand_ms"]:.1f} ms. Green = nearby fingertip; orange = raw object without nearby hand evidence. Sustained status is provisional; driver association and vehicle motion remain unknown. Unsampled frames are not assessed.')
            with st.expander("Annotated still-frame previews (always useful if video playback fails)", expanded=True):
                previews = result["annotated_previews"]
                for preview in previews:
                    st.image(
                        preview["image"],
                        caption=(f"Frame {preview['frame_index']} · about "
                                 f"{preview['time_s']:.2f} seconds — visualization only"),
                        use_container_width=True,
                    )

            st.subheader("6. Legacy B4 event candidate timeline (not D2)")
            st.caption(
                "The table contains unvalidated event candidates from the EAR/MAR rules, "
                "not confirmed blinks or driver-safety findings. Times use nominal FPS."
            )
            import pandas as pd
            events_df = pd.read_csv(io.BytesIO(result["events_csv"]))
            if events_df.empty:
                st.info("No candidate events occurred in the processed segment.")
            else:
                display_cols = [
                    "event_type", "start_s", "end_s", "duration_s",
                    "validation_status", "source_method", "note",
                ]
                display_cols = [col for col in display_cols if col in events_df.columns]
                st.dataframe(events_df[display_cols], hide_index=True, use_container_width=True)
                if "detection_time_s" in events_df and "event_type" in events_df:
                    event_points = events_df[["detection_time_s", "event_type"]].dropna()
                    if not event_points.empty:
                        st.caption("Event candidate timestamps (seconds into the analyzed segment)")
                        st.dataframe(event_points, hide_index=True, use_container_width=True)

            st.subheader("7. Legacy B4 facial measurement timeline (not D2)")
            st.caption(
                "These are image geometry measurements, not validated eye-state, yawn, "
                "gaze or drowsiness labels. Missing measurements remain blank."
            )
            timeline_df = pd.read_csv(io.BytesIO(result["timeline_csv"]))
            if len(timeline_df) != summary["frames_processed"]:
                st.error("Timeline row count mismatch: results cannot be displayed safely.")
                st.stop()
            time_col = "source_time_s"
            eye_cols = [c for c in ("left_ear", "right_ear") if c in timeline_df.columns]
            if time_col in timeline_df.columns and eye_cols:
                st.write("**Eye aspect ratio (EAR)**")
                st.line_chart(timeline_df[[time_col] + eye_cols], x=time_col, y=eye_cols)
            if time_col in timeline_df.columns and "mar" in timeline_df.columns:
                st.write("**Mouth aspect ratio (MAR)**")
                st.line_chart(timeline_df[[time_col, "mar"]], x=time_col, y="mar")
            with st.expander("Inspect frame-by-frame observations"):
                st.dataframe(timeline_df, hide_index=True, use_container_width=True)
            st.subheader("8. Verified downloads")
            st.caption(
                "Downloads occur only when you click a button. None are written automatically "
                "to a permanent local folder. Downloaded reports contain unvalidated rule "
                "observations, not driver-safety or model-accuracy conclusions."
            )
            packaged = result.get("report_zip")
            if not packaged:
                st.error("The export archive is missing; rerun analysis to rebuild it safely.")
            else:
                st.success("Report archive ZIP CRC, member SHA-256 and round-trip checks: PASS")
                st.download_button(
                    "Download full analysis package (ZIP)",
                    data=packaged,
                    file_name="DriverMonitor_C9_Analysis.zip",
                    mime="application/zip", type="primary", use_container_width=True,
                )
                st.caption("Includes original phone/D2 annotated MP4, separate Y3 annotated MP4 and Y3 report, timeline CSV, candidate events CSV, "
                           "summary JSON, D2 eye evidence, phone object and hand evidence report, original B4 integrity manifest and package manifest. "
                           "The original uploaded video and model files are excluded.")
                file_buttons = [
                    ("Timeline CSV", "uploaded_video_timeline.csv", "timeline_csv", "text/csv"),
                    ("Candidate events CSV", "uploaded_video_events.csv", "events_csv", "text/csv"),
                    ("Analysis summary JSON", "uploaded_video_summary.json", "summary_json", "application/json"),
                    ("Original export manifest JSON", "uploaded_video_export_manifest.json", "source_manifest_json", "application/json"),
                    ("Combined Y3 annotated video MP4", "combined_y3_annotated.mp4", "yawning_annotated_mp4", "video/mp4"),
                    ("Original phone/D2 annotated video MP4", "uploaded_video_annotated.mp4", "annotated_mp4", "video/mp4"),
                    ("Y3 yawning evidence JSON", "y3_yawning_report.json", "yawning_report_json", "application/json"),
                    ("D2 eye-closure evidence JSON", "d2_eye_evidence.json", "d2_report_json", "application/json"),
                    ("Phone object observations JSON", "phone_object_report.json", "phone_report_json", "application/json"),
                ]
                for label, fname, key, mimetype in file_buttons:
                    st.download_button(
                        f"Download {label}", data=result[key], file_name=fname,
                        mime=mimetype, use_container_width=True, key=f"c9_dl_{key}",
                    )
            st.info(
                "Use the sidebar controls to clear analysis results without deleting the upload, "
                "or reset both for a new video. The original input, Kaggle models and "
                "previously saved VS-B outputs are unchanged."
            )


if __name__ == "__main__":
    main()
