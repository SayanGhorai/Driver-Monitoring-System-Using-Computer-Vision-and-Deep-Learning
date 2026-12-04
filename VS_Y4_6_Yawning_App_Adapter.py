"""Bounded Y3 yawning overlay for C9. All per-upload outputs are temporary."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
VIDEO_RUNTIME_HASH = 'ed922c8516e84738f1871081e89d722c55f8d8de94d2e8852253148e6a24f4c6'
MODEL_HASH = '6180dafc98286486daf6a16b9d048371580b88141d2a743cc0bed698d2891ed2'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def frame_label(i, fps, rows, confirmations):
    """Use only the current sample and confirmations at or before this frame."""
    t = i / fps
    confirmed = sum(c <= t + 1e-9 for c in confirmations)
    row = rows.get(i)
    if row is None:
        status = 'NOT SAMPLED'
    elif not row['temporal_valid']:
        status = 'UNKNOWN / WARMUP'
    else:
        status = f"ML score {row['ml_score']:.2f} (unvalidated)"
    return f'Y3: {status}', f'Y3 ML candidates confirmed so far: {confirmed}'


def make_report(source, base, total, fps):
    rows = []
    ml, mar = [], []
    flags = []
    if fps < 15:
        status = 'UNASSESSABLE'
        flags = ['SOURCE_FPS_BELOW_TARGET']
        geometry = temporal = 0
    else:
        need(digest(ROOT / 'VS_Y4_5_Yawning_Video_Runtime.py') == VIDEO_RUNTIME_HASH,
             'Y4.5 implementation changed')
        from VS_Y4_5_Yawning_Video_Runtime import YawningVideoRuntime
        runtime = YawningVideoRuntime()
        # The extractor stops BEFORE decoding a frame at or beyond limit_s.
        # Half a frame below total/fps includes exactly frames 0..total-1.
        output = runtime.analyze_video(source, limit_s=(total - 0.5) / fps)
        result = output['inference']
        need(output['frames_decoded'] == total and abs(output['source_fps'] - fps) < 1e-6,
             'Y3 and existing pipeline frame bounds differ')
        for i, t, g, v, m, b in zip(output['source_frame_indices'], output['timestamps_s'],
                output['valid_geometry'], result['temporal_valid'], result['ml_scores'], result['mar_scores']):
            i, t = int(i), float(t)
            need(0 <= i < total and abs(t - i/fps) < 1e-6, 'Y3 timestamp mismatch')
            rows.append({'frame_index': i, 'timestamp_s': t, 'geometry_valid': bool(g),
                         'temporal_valid': bool(v), 'ml_score': float(m) if v else None,
                         'mar': float(b) if v else None})
        need(len(rows) == output['observations'] and len({r['frame_index'] for r in rows}) == len(rows),
             'Y3 row alignment mismatch')
        ml, mar = result['ml_events'], result['mar_events']
        geometry, temporal = result['valid_geometry_observations'], result['valid_temporal_observations']
        need(sum(r['geometry_valid'] for r in rows) == geometry and sum(r['temporal_valid'] for r in rows) == temporal,
             'Y3 coverage mismatch')
        status = result['status']
        # A bounded prefix is intentional; it does not imply the upload was fully processed.
        flags = [f for f in output['quality_flags'] if f != 'FULL_VIDEO_NOT_PROCESSED']
    for event in list(ml) + list(mar):
        t = float(event['confirmation_s'])
        need(math.isfinite(t) and 0 <= t <= total/fps + 1e-6, 'Invalid event confirmation timestamp')
    n = len(rows)
    return {'source_video_sha256': digest(source), 'base_annotated_sha256': digest(base),
            'source_frames': total, 'source_fps': fps, 'model': 'LR_COMBINED', 'model_sha256': MODEL_HASH,
            'score_threshold': .90, 'minimum_duration_s': 1.0, 'mar_threshold': .25,
            'mar_minimum_duration_s': 1.5, 'analysis_status': status, 'observations': n,
            'valid_geometry_observations': geometry, 'valid_temporal_observations': temporal,
            'geometry_coverage': geometry/n if n else 0.0, 'temporal_coverage': temporal/n if n else 0.0,
            'quality_flags': flags, 'rows': rows, 'ml_events': ml, 'mar_events': mar,
            'scores_calibrated': False, 'event_fusion_applied': False, 'driver_association_validated': False,
            'mouth_visibility_validated': False, 'safety_assessment': False, 'deployment_approved': False,
            'scope': 'FIRST_N_SOURCE_FRAMES_ONLY', 'legacy_overlay_preserved': True}


def overlay(base, output, report, ffmpeg):
    total, fps = report['source_frames'], report['source_fps']
    rows = {r['frame_index']: r for r in report['rows']}
    confirmations = [float(e['confirmation_s']) for e in report['ml_events']]
    cap = cv2.VideoCapture(str(base))
    try:
        need(cap.isOpened(), 'Cannot reopen existing combined video')
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        need(w > 0 and h > 0 and w % 2 == 0 and h % 2 == 0 and abs(cap.get(cv2.CAP_PROP_FPS)-fps)<.01,
             'Combined video geometry/FPS mismatch')
        # Add a separate strip; never paint over existing phone/D2 overlays.
        strip = 62
        with tempfile.TemporaryDirectory(prefix='y3_encode_', dir=output.parent) as td:
            log = Path(td) / 'ffmpeg.log'
            with log.open('wb') as err:
                proc = subprocess.Popen([ffmpeg, '-hide_banner','-loglevel','error','-nostdin','-n',
                    '-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h+strip}','-r',f'{fps:.10f}',
                    '-i','pipe:0','-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','23',
                    '-pix_fmt','yuv420p','-movflags','+faststart',str(output)], stdin=subprocess.PIPE, stderr=err)
                try:
                    for i in range(total):
                        ok, frame = cap.read()
                        need(ok and frame.shape == (h,w,3), 'Combined frame alignment failure')
                        canvas = cv2.copyMakeBorder(frame,0,strip,0,0,cv2.BORDER_CONSTANT,value=(16,20,27))
                        labels = frame_label(i,fps,rows,confirmations)
                        if report['observations'] == 0:
                            labels = ('Y3: UNAVAILABLE (source FPS below 15)', labels[1])
                        for text, y in zip(labels,(h+22,h+47)):
                            size = cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,.52,1)[0][0]
                            scale = min(.52, .52*max(1,w-12)/max(1,size))
                            cv2.putText(canvas,text,(5,y),cv2.FONT_HERSHEY_SIMPLEX,scale,(0,255,255),1,cv2.LINE_AA)
                        proc.stdin.write(np.ascontiguousarray(canvas).tobytes())
                    need(not cap.read()[0], 'Combined video contains excess frames')
                    proc.stdin.close()
                    need(proc.wait(timeout=60)==0, 'Y3 H264 encoding failed')
                finally:
                    if proc.poll() is None:
                        proc.kill(); proc.wait()
                    if proc.stdin and not proc.stdin.closed:
                        proc.stdin.close()
        probe = cv2.VideoCapture(str(output))
        try:
            count = 0
            need(probe.isOpened() and abs(probe.get(cv2.CAP_PROP_FPS)-fps)<.01, 'Y3 output FPS mismatch')
            while count <= total:
                ok, frame = probe.read()
                if not ok: break
                need(frame.shape == (h+strip,w,3), 'Y3 output dimensions mismatch')
                count += 1
            need(count == total, 'Y3 output frame count mismatch')
        finally:
            probe.release()
        need(0 < output.stat().st_size <= 100*1024**2, 'Y3 video size limit exceeded')
    finally:
        cap.release()


def main():
    p=argparse.ArgumentParser()
    for n in ('video','base','output','report','phone-python'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--frames',type=int,required=True)
    p.add_argument('--fps',type=float,required=True)
    a=p.parse_args()
    need(1<=a.frames<=240 and math.isfinite(a.fps) and 1<=a.fps<=120, 'Invalid frame bound')
    need(len({x.resolve() for x in (a.video,a.base,a.output,a.report)})==4 and not a.output.exists() and not a.report.exists(), 'Invalid output paths')
    ffmpeg=subprocess.run([str(a.phone_python),'-B','-c','import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())'],capture_output=True,text=True,check=True,timeout=20).stdout.strip()
    need(Path(ffmpeg).is_file(),'Existing H264 encoder unavailable')
    report=make_report(a.video,a.base,a.frames,a.fps)
    overlay(a.base,a.output,report,ffmpeg)
    need(digest(a.video)==report['source_video_sha256'] and digest(a.base)==report['base_annotated_sha256'], 'Input changed')
    report['yawning_annotated_sha256']=digest(a.output)
    report['overlay_frames']=a.frames
    with a.report.open('x',encoding='utf-8') as f:
        json.dump(report,f,indent=2,allow_nan=False,default=json_default)
    print('Y3 bounded inference and overlay: PASS')

if __name__=='__main__':
    main()
