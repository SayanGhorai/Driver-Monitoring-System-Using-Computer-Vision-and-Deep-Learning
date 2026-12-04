"""Local C9 end-to-end integration gate, no persistent video exports."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib, io, json, zipfile
from time import perf_counter
import VS_C9_DriverMonitor_App as app
from VS_Y4_6_Yawning_App_Adapter import frame_label

ROOT=Path(__file__).resolve().parent
C8=ROOT/'VS_C8_DriverMonitor_App.py'
C8_HASH='9ac50fb63dc71461cdb3ded173aa75370aaf333fd7b3253f5632183a48cc2dfa'

def main():
    start=perf_counter()
    print('Y4.6B - C9 LOCAL INTEGRATION START',flush=True)
    assert app.sha256(C8.read_bytes())==C8_HASH
    # Unit test for causal overlay semantics, no future confirmation leakage.
    row={45:{'temporal_valid':True,'ml_score':.95},46:{'temporal_valid':False,'ml_score':None}}
    assert '0' == frame_label(44,15,row,[3.0])[1].split()[-1]
    assert '1' == frame_label(45,15,row,[3.0])[1].split()[-1]
    assert 'UNKNOWN' in frame_label(46,15,row,[3.0])[0]
    assert 'NOT SAMPLED' in frame_label(47,15,row,[3.0])[0]
    print('Overlay causal timestamps and missing evidence: PASS',flush=True)
    video=ROOT/'sample_videos'/'driver_sample.mp4'
    source=video.read_bytes()
    meta=app.get_metadata(source,video.suffix)
    before={p.name for p in ROOT.glob('dm_c4_run_*')}
    print('Running actual combined phone/D2/Y3 analysis...',flush=True)
    result=app.run_guarded_analysis(source,video.suffix)
    after={p.name for p in ROOT.glob('dm_c4_run_*')}
    assert after==before, 'Temporary run directory not cleaned up'
    y3=result['yawning_report']
    total=result['annotated_frames_verified']
    assert total==240 and y3['source_frames']==total
    assert y3['observations']==150 and y3['valid_temporal_observations']>0
    assert y3['scope']=='FIRST_N_SOURCE_FRAMES_ONLY'
    assert y3['event_fusion_applied'] is False
    assert result['d2_report']['final_annotated_sha256']==app.sha256(result['annotated_mp4'])
    assert result['phone_report']['annotated_video_sha256']==app.sha256(result['annotated_mp4'])
    with zipfile.ZipFile(io.BytesIO(result['report_zip'])) as z:
        assert z.testzip() is None
        manifest=json.loads(z.read('VS_C9_download_manifest.json'))
        assert set(z.namelist())==set(manifest['files'])|{'VS_C9_download_manifest.json'}
        assert len(manifest['files'])==9
        for name, info in manifest['files'].items():
            data=z.read(name)
            assert app.sha256(data)==info['sha256'] and len(data)==info['bytes']
        assert z.read('combined_y3_annotated.mp4')==result['yawning_annotated_mp4']
        assert z.read('y3_yawning_report.json')==result['yawning_report_json']
        assert manifest['original_video_included'] is False and manifest['saved_models_included'] is False
    assert app.sha256(C8.read_bytes())==C8_HASH
    print('Phone/D2 report linkage: PASS')
    print('Y3 source and both video hashes: PASS')
    print('Processed frames:',total)
    print('Y3 sampled observations:',y3['observations'])
    print('Y3 temporal coverage:',y3['temporal_coverage'])
    print('Y3 ML candidates:',len(y3['ml_events']))
    print('Y3 MAR candidates:',len(y3['mar_events']))
    print('Verified ZIP files:',len(manifest['files']),'plus manifest')
    print('Temporary run cleanup: PASS')
    print('Original C8 source preserved: PASS')
    timestamp=datetime.now(timezone.utc)
    report={'stage':'Y4.6B','status':'C9_COMBINED_INTEGRATION_PASS','created_at_utc':timestamp.isoformat(),
        'c8_sha256':C8_HASH,'c9_sha256':app.sha256(Path(app.__file__).read_bytes()),
        'adapter_sha256':app.sha256((ROOT/'VS_Y4_6_Yawning_App_Adapter.py').read_bytes()),
        'frames':total,'y3_observations':y3['observations'],'y3_temporal_coverage':y3['temporal_coverage'],
        'ml_events':len(y3['ml_events']),'mar_events':len(y3['mar_events']), 'zip_members_verified':len(manifest['files']),
        'temporary_cleanup':True,'browser_ui_verified':False,'two_session_trial_repeated':False,
        'deployment_approved':False,'elapsed_s':round(perf_counter()-start,3)}
    path=app.Y3_PRIVATE/'diagnostics'/('Y4_6B_C9_Integration_'+timestamp.strftime('%Y%m%d_%H%M%S_%f')+'.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,allow_nan=False)
    print('Saved report:',path)
    print('Y4.6B: PASS')
    print('Browser UI verification: PENDING')

if __name__=='__main__':main()
