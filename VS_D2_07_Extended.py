"""Bounded 60–90s D2-only local mode. No phone/yawn/attention assessment."""
from pathlib import Path
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
MAX_FRAMES = 2700
MAX_OUTPUT = 100 * 1024 * 1024


def frame_budget(fps, seconds):
    if seconds not in (60, 90):
        raise ValueError('Select 60 or 90 seconds.')
    if not math.isfinite(fps) or not 15 <= fps <= 30:
        raise ValueError('Extended mode supports nominal FPS 15–30 only.')
    # 60 seconds of observed elapsed time needs a sample at t=60.
    return min(MAX_FRAMES + 1, math.ceil(fps * seconds) + 1)


def pack_result(video, report):
    data = {'d2_extended_annotated.mp4': video,
            'd2_extended_report.json': json.dumps(report, indent=2, allow_nan=False).encode()}
    manifest = {'stage':'VS-C8-D2-EXTENDED', 'original_video_included':False,
                'models_included':False, 'files':{n:{'bytes':len(b), 'sha256':hashlib.sha256(b).hexdigest()} for n,b in data.items()}}
    stream = io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as z:
        for n,b in data.items(): z.writestr(n,b)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    packed = stream.getvalue()
    with zipfile.ZipFile(io.BytesIO(packed)) as z:
        if z.testzip() is not None or any(z.read(n)!=b for n,b in data.items()):
            raise RuntimeError('Extended report archive mismatch.')
    return packed


def analyze_extended(source, suffix, seconds=90):
    # Import lazily, keeping pure budget/archive tests independent of Streamlit.
    from VS_C7_DriverMonitor_App import (get_metadata, subprocess_checked, decode_count,
        verify_d2, sha256, PHONE_PYTHON, make_annotated_previews)
    meta = get_metadata(source, suffix)
    fps = meta['fps']; budget = frame_budget(fps, seconds)
    if max(meta['width'],meta['height']) > 1280 or min(meta['width'],meta['height']) > 720:
        raise ValueError('Extended mode supports up to 1280x720 or 720x1280.')
    if meta['width']%2 or meta['height']%2:
        raise ValueError('Extended H264 output requires even video dimensions.')
    with tempfile.TemporaryDirectory(prefix='dm_c8_extended_',dir=ROOT) as td:
        p=Path(td); inp=p/('source'+suffix); inp.write_bytes(source)
        raw=p/'d2_raw.mp4'; report_path=p/'report.json'; final=p/'d2_h264.mp4'
        subprocess_checked([sys.executable,str(ROOT/'VS_C8_Extended_Annotated.py'),
            '--video',str(inp),'--output',str(raw),'--max-frames',str(budget),
            '--d2-report',str(report_path)],timeout=600)
        report=json.loads(report_path.read_bytes()); total=decode_count(raw,budget)
        if not 1<=total<=budget: raise RuntimeError('Extended decoded count outside bound.')
        verify_d2(report,sha256(source),total,sha256(raw.read_bytes()))
        if abs(report['fps']-fps)>1e-6: raise RuntimeError('FPS mismatch.')
        # Existing local FFmpeg, no new package or model installation.
        exe=subprocess.check_output([str(PHONE_PYTHON),'-c','import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())'],text=True,timeout=30).strip()
        if not Path(exe).is_file(): raise RuntimeError('Existing FFmpeg missing.')
        subprocess_checked([exe,'-hide_banner','-loglevel','error','-nostdin','-n','-i',str(raw),'-an',
            '-c:v','libx264','-threads','2','-preset','veryfast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(final)],timeout=180)
        if final.stat().st_size>MAX_OUTPUT or decode_count(final,budget)!=total:
            raise RuntimeError('Extended H264 size or frame count mismatch.')
        video=final.read_bytes()
        report.update(stage='VS-C8-D2-EXTENDED',final_annotated_sha256=sha256(video),
            requested_duration_s=seconds,frame_budget=budget,source_metadata=meta,
            observed_elapsed_s=(total-1)/fps,phone_status='NOT_ASSESSED',
            yawning_status='NOT_ASSESSED',attention_status='NOT_ASSESSED')
        # Independent recomputation of the final rolling window using the recorded states.
        rows=report['rows']; last=rows[-1]; start=max(0,last['timestamp_s']-60)
        reset_indices=[i for i,r in enumerate(rows) if r['reset_reason']]
        first=reset_indices[-1] if reset_indices else 0
        valid=closed=0.
        for a,b in zip(rows[first:-1],rows[first+1:]):
            dt=max(0.,b['timestamp_s']-max(a['timestamp_s'],start))
            if a['eye_state'] in ('OPEN','CLOSED') and b['eye_state'] in ('OPEN','CLOSED'):
                valid+=dt; closed+=dt*(a['eye_state']=='CLOSED')
        if last['timestamp_s']-rows[first]['timestamp_s']<60-1e-9:
            expected='INSUFFICIENT_DURATION'
        elif valid/60<.6-1e-9 or valid<=0:
            expected='INSUFFICIENT_COVERAGE'
        else: expected='AVAILABLE'
        if expected!=last['perclos_status'] or expected!=report['perclos_status']:
            raise RuntimeError('Independent final PERCLOS status mismatch.')
        if expected=='AVAILABLE' and (abs(closed/valid-last['closed_eye_fraction_proxy'])>1e-8 or abs(valid/60-last['perclos_valid_coverage'])>1e-8):
            raise RuntimeError('Independent PERCLOS calculation mismatch.')
        report['independent_final_window_check']='PASS'
        return {'report':report,'video':video,'zip':pack_result(video,report),
                'previews':make_annotated_previews(final,total,fps)}


def extended_ui(gate):
    import streamlit as st
    from VS_C7_DriverMonitor_App import get_metadata, sha256
    st.title('DriverMonitor — Extended D2')
    st.info('Eye-closure evidence only. Phone, yawning and attention are NOT ASSESSED in this mode. Nominal-FPS timestamps; not a safety assessment.')
    st.caption('First 60 or 90 seconds (up to 2701 frames including the endpoint sample). 50 MiB, 15–30 FPS, up to 720p. Private local processing.')
    if 'c8_generation' not in st.session_state: st.session_state.c8_generation=0
    if st.sidebar.button('Reset extended upload and results'):
        st.session_state.pop('c8_result',None); st.session_state.c8_generation+=1; st.rerun()
    u=st.file_uploader('Upload prerecorded video',type=['mp4','avi','mov'],key=f"c8_upload_{st.session_state.c8_generation}")
    seconds=st.radio('Analysis window (seconds)',[60,90],index=1,horizontal=True,key='c8_seconds')
    if u is None:
        st.session_state.pop('c8_result',None); return
    source=u.getvalue(); suffix=Path(u.name).suffix.lower(); key=(sha256(source),seconds)
    try: meta=get_metadata(source,suffix); frame_budget(meta['fps'],seconds)
    except Exception as e: st.error(str(e)); return
    st.write(f"{meta['width']} × {meta['height']} · {meta['fps']:.2f} FPS · estimated duration {meta['duration_s']} s")
    if st.session_state.get('c8_key')!=key:
        st.session_state.pop('c8_result',None); st.session_state.c8_key=key
    if st.button('Analyze extended D2',type='primary'):
        st.session_state.pop('c8_result',None)
        if not gate.acquire(blocking=False): st.error('Demo busy. Retry when the other analysis finishes.')
        else:
            try:
                with st.spinner('Analyzing eye-closure evidence locally...'):
                    st.session_state.c8_result=analyze_extended(source,suffix,seconds)
            except Exception as e: st.error(str(e))
            finally: gate.release()
    result=st.session_state.get('c8_result')
    if result is None: return
    r=result['report']; c=st.columns(4)
    c[0].metric('Frames',r['frames_processed']); c[1].metric('Observed seconds',f"{r['observed_elapsed_s']:.2f}")
    c[2].metric('Prolonged candidates',r['prolonged_candidates']); c[3].metric('Long candidates (subset)',r['long_candidates'])
    st.write('PERCLOS proxy:',r['perclos_status'])
    if r['perclos_last_fraction'] is not None: st.write(f"Final window: {r['perclos_last_fraction']:.2%}; valid coverage {r['perclos_last_coverage']:.2%}")
    st.write('Available window observations:',r['perclos_available_frames'])
    st.caption('Rolling proxy of observed EAR closure, not physiological drowsiness. Eye visibility and driver association unverified. Scene cuts reset the window.')
    st.success('Independent final window and annotated frame count verified')
    import pandas as pd
    st.video(result['video'])
    if r['events']: st.dataframe(pd.DataFrame(r['events']))
    else: st.caption('No prolonged closure candidates in analyzed segment.')
    df=pd.DataFrame(r['rows'])
    if df['mean_ear'].notna().any(): st.line_chart(df[['timestamp_s','mean_ear']],x='timestamp_s',y='mean_ear')
    if df['closed_eye_fraction_proxy'].notna().any():
        st.line_chart(df[['timestamp_s','closed_eye_fraction_proxy']],x='timestamp_s',y='closed_eye_fraction_proxy')
    with st.expander('Annotated still previews'):
        for preview in result['previews']:
            st.image(preview['image'],caption=f"Frame {preview['frame_index']} — {preview['time_s']} s")
    st.download_button('Download verified extended report ZIP',result['zip'],file_name='DriverMonitor_C8_Extended_Analysis.zip',mime='application/zip')
