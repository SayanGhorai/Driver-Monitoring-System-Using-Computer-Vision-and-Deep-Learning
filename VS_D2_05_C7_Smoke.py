"""Local full pipeline smoke; no persistent video or report exports."""
from pathlib import Path
import io
import json
import zipfile
from VS_C7_DriverMonitor_App import analyze_upload, build_verified_export_zip, get_metadata

ROOT = Path(__file__).resolve().parent
path = ROOT / 'sample_videos' / 'driver_sample.mp4'
source = path.read_bytes()
print('Metadata:', get_metadata(source, path.suffix), flush=True)
print('Running bounded C7 pipeline...', flush=True)
result = analyze_upload(source, path.suffix)
packed, manifest = build_verified_export_zip(result)
d2 = result['d2_report']; phone = result['phone_report']
with zipfile.ZipFile(io.BytesIO(packed)) as z:
    assert z.testzip() is None
    assert 'd2_eye_evidence.json' in z.namelist()
    assert json.loads(z.read('d2_eye_evidence.json')) == d2
    assert 'phone_object_report.json' in z.namelist()
    assert json.loads(z.read('phone_object_report.json')) == phone
assert d2['frames_processed'] == result['annotated_frames_verified'] == phone['source_frames']
print(json.dumps({'frames':d2['frames_processed'],'eye_states':d2['eye_state_counts'],
                  'prolonged_candidates':d2['prolonged_candidates'],'long_candidates':d2['long_candidates'],
                  'perclos_status':d2['perclos_status'],'scene_reset_candidates':d2['scene_reset_candidates'],
                  'phone_sampled_frames':phone['sampled_frames'],'phone_candidates':phone['frames_with_candidates'],
                  'hand_supported_frames':phone['near_hand_frames'],'report_members':len(manifest['files'])+1,
                  'physiological_drowsiness_validated':False}, indent=2))
print('C7 full pipeline and report ZIP: PASS')
print('Persistent video or report export: NO')
