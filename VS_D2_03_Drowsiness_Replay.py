from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
import hashlib
import zipfile
import json

import numpy as np

from VS_D2_02_Drowsiness_Runtime import DrowsinessRuntime


ROOT = Path(__file__).resolve().parent

HANDOFF = (
    ROOT / "Kaggle dataset"
    / "DriverMonitor_D2_Drowsiness_Final_Handoff"
)

CONFIG = HANDOFF / "D2_Drowsiness_Runtime_Config.json"

CHECKPOINT = (
    HANDOFF / "DriverMonitor_D2_Feature_Checkpoint.zip"
)

MODEL_DIR = HANDOFF / "D2_Cell06_Eye_State_Models"

TEMPORAL = json.loads(
    (MODEL_DIR / "temporal_event_evaluation.json")
    .read_text(encoding="utf-8")
)

reference_lookup = {
    r["recording_id"]: r
    for r in TEMPORAL["recording_results"]
}

EVENT_TYPES = [
    "blink",
    "prolonged_closure",
    "long_closure"
]


def mask_events(mask):

    padded = np.concatenate([
        [False], mask, [False]
    ]).astype(np.int8)

    changes = np.diff(padded)

    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)

    return [
        (int(a), int(b - 1))
        for a, b in zip(starts, ends)
    ]


def match_events(reference, predicted):

    i = j = matched = 0

    while i < len(reference) and j < len(predicted):

        a, b = reference[i]
        c, d = predicted[j]

        if b < c:

            i += 1

        elif d < a:

            j += 1

        else:

            matched += 1
            i += 1
            j += 1

    return {
        "tp": matched,
        "fp": len(predicted) - matched,
        "fn": len(reference) - matched
    }


def metrics(counts):

    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]

    return {
        **dict(counts),
        "precision": (
            tp / (tp + fp)
            if tp + fp else None
        ),
        "recall": (
            tp / (tp + fn)
            if tp + fn else None
        ),
        "f1": (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else None
        )
    }


aggregates = {
    split: {
        event: Counter()
        for event in EVENT_TYPES
    }
    for split in ["val", "test"]
}

recording_results = []

total_frames = 0
total_state_mismatches = 0

perclos_differences = {
    "val": [],
    "test": []
}

print("\n2. REPLAYING SAVED VIDEO FEATURES")

with zipfile.ZipFile(CHECKPOINT) as z:

    extraction = json.loads(
        z.read("D2_Cell04_Feature_Extraction.json")
    )

    records = [
        r for r in extraction["recordings"]
        if r["split"] in ["val", "test"]
    ]

    assert len(records) == 6

    for number, record in enumerate(records, 1):

        split = record["split"]

        recording_id = record["recording_id"]

        previous = reference_lookup[recording_id]

        payload = z.read(
            "D2_Cell04_Eye_Features/"
            + record["feature_file"]
        )

        assert hashlib.sha256(
            payload
        ).hexdigest() == record["sha256"]

        with np.load(
            BytesIO(payload),
            allow_pickle=False
        ) as data:

            features = data["features"]
            labels = data["eye_labels"]
            valid = data["valid_geometry"]
            face_counts = data["face_counts"]
            timestamps = data["timestamps_s"]
            blink_labels = data["blink_labels"]
            fps = float(data["fps"])

        engine = DrowsinessRuntime.from_config(CONFIG)

        n = len(timestamps)

        assert n == record["frames"]

        valid = (
            valid
            & np.isfinite(features).all(axis=1)
            & (face_counts == 1)
        )

        expected_closed = (
            valid
            & (features[:, 2] <= engine.threshold)
        )

        states = np.full(n, -1, dtype=np.int8)

        runtime_events = {
            name: [] for name in EVENT_TYPES
        }

        closure_start = None
        reached_prolonged = False
        reached_long = False

        windows = {}

        for w in previous["perclos_windows"]:

            index = round(w["end_s"] * fps)

            if index < n:
                windows[index] = w

        window_errors = []
        window_unavailable = 0

        for i in range(n):

            result = engine.update(
                float(timestamps[i]),
                float(features[i, 2]),
                geometry_valid=bool(valid[i]),
                face_count=int(face_counts[i]),
                eye_visibility_ok=None
            )

            state = result["eye_state"]

            states[i] = {
                "UNKNOWN": -1,
                "OPEN": 0,
                "CLOSED": 1
            }[state]

            if not valid[i]:

                assert state == "UNKNOWN"

                assert not result["prolonged_closure"]
                assert not result["long_closure"]

            assert result["safety_assessment"] is False

            if state == "CLOSED":

                if closure_start is None:

                    closure_start = i
                    reached_prolonged = False
                    reached_long = False

                reached_prolonged |= result[
                    "prolonged_closure"
                ]

                reached_long |= result[
                    "long_closure"
                ]

            elif closure_start is not None:

                event = (closure_start, i - 1)

                if reached_prolonged:

                    runtime_events[
                        "prolonged_closure"
                    ].append(event)

                if reached_long:

                    runtime_events[
                        "long_closure"
                    ].append(event)

                completed = result["completed_event"]

                if (
                    completed
                    and completed[
                        "experimental_blink_candidate"
                    ]
                ):

                    runtime_events["blink"].append(event)

                closure_start = None

            if i in windows:

                prior = windows[i][
                    "runtime_closed_eye_fraction"
                ]

                current = result[
                    "closed_eye_fraction_proxy"
                ]

                if prior is not None and current is not None:

                    window_errors.append(
                        abs(prior - current)
                    )

                elif prior is not None:

                    window_unavailable += 1

        # Account for sustained closure at the video end.

        if closure_start is not None:

            event = (closure_start, n - 1)

            if reached_prolonged:

                runtime_events[
                    "prolonged_closure"
                ].append(event)

            if reached_long:

                runtime_events[
                    "long_closure"
                ].append(event)

        expected_states = np.where(
            valid,
            expected_closed.astype(np.int8),
            -1
        )

        mismatches = int(
            np.count_nonzero(states != expected_states)
        )

        total_frames += n
        total_state_mismatches += mismatches

        closed_reference = mask_events(labels == 1)

        references = {
            "blink": mask_events(blink_labels == 1),

            "prolonged_closure": [
                (a, b) for a, b in closed_reference
                if (b - a + 1) / fps >= engine.prolonged_s
            ],

            "long_closure": [
                (a, b) for a, b in closed_reference
                if (b - a + 1) / fps >= engine.long_s
            ]
        }

        details = {
            "recording_id": recording_id,
            "split": split,
            "frames": n,
            "eye_state_mismatches": mismatches,
            "unknown_frames": int((states == -1).sum()),
            "events": {}
        }

        print("\n" + "-" * 65)
        print(f"Recording {number}/{len(records)}")
        print("Participant:", record["group"], record["subject"])
        print("Split:", split)
        print("Frames:", n)
        print("Eye-state mismatches:", mismatches)

        for name in EVENT_TYPES:

            counts = match_events(
                references[name],
                runtime_events[name]
            )

            aggregates[split][name].update(counts)

            details["events"][name] = {
                "windows_runtime": metrics(counts),
                "kaggle": previous["events"][name]
            }

            print(
                f"{name}: "
                f"Runtime TP={counts['tp']} "
                f"FP={counts['fp']} "
                f"FN={counts['fn']} | "
                f"Kaggle TP={previous['events'][name]['tp']}"
            )

        perclos_differences[split].extend(
            window_errors
        )

        details["perclos_comparable_windows"] = len(
            window_errors
        )

        details["perclos_unavailable_windows"] = (
            window_unavailable
        )

        details["perclos_runtime_vs_kaggle_mae_pp"] = (
            float(np.mean(window_errors) * 100)
            if window_errors else None
        )

        print(
            "Comparable PERCLOS windows:",
            len(window_errors)
        )

        print(
            "PERCLOS implementation difference (pp):",
            details["perclos_runtime_vs_kaggle_mae_pp"]
        )

        print("Newly unavailable windows:", window_unavailable)

        recording_results.append(details)


# ------------------------------------------------------------
# Final replay comparison
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("3. RUNTIME REPLAY SUMMARY")
print("=" * 65)

summary = {}

for split in ["val", "test"]:

    print("\n", split.upper())

    summary[split] = {}

    for name in EVENT_TYPES:

        result = metrics(aggregates[split][name])

        prior = TEMPORAL["summary"][split][name]

        summary[split][name] = {
            "windows_runtime": result,
            "kaggle": prior
        }

        print("\nEvent:", name)

        for key in ["precision", "recall", "f1"]:

            current = result[key]
            baseline = prior[key]

            print(
                f"{key}: "
                f"Runtime={current*100:.2f}% | "
                f"Kaggle={baseline*100:.2f}%"
                if current is not None and baseline is not None
                else f"{key}: N/A"
            )

        print(
            f"TP={result['tp']} | "
            f"FP={result['fp']} | "
            f"FN={result['fn']}"
        )

    errors = perclos_differences[split]

    summary[split]["perclos"] = {
        "comparable_windows": len(errors),
        "runtime_vs_kaggle_mae_pp": (
            float(np.mean(errors) * 100)
            if errors else None
        ),
        "maximum_difference_pp": (
            float(max(errors) * 100)
            if errors else None
        )
    }

    print("\nPERCLOS comparison:")

    print(json.dumps(
        summary[split]["perclos"],
        indent=2
    ))


assert total_frames == 32599

REPORT = (
    ROOT / "diagnostics"
    / "VS_D2_03_Drowsiness_Replay_Report.json"
)

REPORT.parent.mkdir(
    parents=True, exist_ok=True
)

report = {
    "stage": "VS-D2-03",
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "recordings": len(recording_results),
    "frames_replayed": total_frames,
    "eye_state_mismatches": total_state_mismatches,
    "recording_results": recording_results,
    "summary": summary,
    "eye_visibility_independently_verified": False,
    "feature_extraction_repeated": False,
    "threshold_modified": False,
    "model_retrained": False,
    "existing_application_modified": False,
    "runtime_parity_approved": False,
    "physiological_drowsiness_validated": False
}

REPORT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("VS-D2-03 REPLAY COMPLETE")
print("=" * 65)

print("Recordings replayed:", len(recording_results))
print("Frames replayed:", total_frames)
print("Eye-state mismatches:", total_state_mismatches)

print(
    "Eye-state parity:",
    "PASS" if total_state_mismatches == 0
    else "REVIEW REQUIRED"
)

print("Temporal parity: REVIEW RESULTS")
print("Eye visibility independently verified: NO")
print("Feature extraction repeated: NO")
print("Threshold modified: NO")
print("Model retrained: NO")
print("Existing application modified: NO")

print("Report:", REPORT)
