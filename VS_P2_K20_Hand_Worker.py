"""Run the already tested K19 visual gate in the main MediaPipe environment."""
from pathlib import Path
import argparse, json, time, math
import cv2
from VS_P2_K19_Hand_Temporal_Pilot import sha, assess, VisualStreak
from VS_P2_Phone_Visual_Evidence import MediaPipeHandDetector

HAND_HASH='fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'

def enrich(video, raw, hand):
    if sha(video)!=raw['source_video_sha256']: raise RuntimeError('Source hash mismatch')
    cap=cv2.VideoCapture(str(video)); rows=[]; gate=VisualStreak(); cursor=0
    try:
        if not cap.isOpened(): raise RuntimeError('Cannot open source')
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps<=0 or abs(fps-raw['source_fps'])>.001: raise RuntimeError('FPS mismatch')
        for r in raw['records']:
            i=r['frame_index']; t=i/fps
            if not cursor<=i<raw['source_frames'] or abs(t-r['source_time_s'])>1e-4: raise RuntimeError('Sample mismatch')
            while cursor<=i:
                ok,frame=cap.read(); cursor+=1
                if not ok: raise RuntimeError('Hand sample decode failed')
            start=time.perf_counter(); hands=hand.detect(frame,t); ms=(time.perf_counter()-start)*1000
            status,near=assess(r['phone_boxes'],hands)
            rows.append({**r,'hand_count':len(hands),'near_phone_boxes':near,'status':status,'sustained_visual_candidate':gate.step(t,near),'hand_ms':round(ms,2)})
    finally: cap.release()
    return rows

def main():
    p=argparse.ArgumentParser()
    for name in ('video','raw','output','hand-model'): p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args(); cv2.setNumThreads(1)
    if sha(a.hand_model)!=HAND_HASH or a.output.exists(): raise RuntimeError('Invalid hand model or output')
    raw=json.loads(a.raw.read_text(encoding='utf-8'))
    hand=MediaPipeHandDetector(a.hand_model)
    try: rows=enrich(a.video,raw,hand)
    finally: hand.close()
    with a.output.open('x',encoding='utf-8') as f: json.dump({'source_video_sha256':raw['source_video_sha256'],'hand_model_sha256':HAND_HASH,'records':rows},f,allow_nan=False)

if __name__=='__main__': main()
