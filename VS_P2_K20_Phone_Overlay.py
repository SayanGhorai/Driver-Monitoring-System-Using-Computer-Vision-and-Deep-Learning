"""Local-only YOLO26s object evidence overlay; never asserts driver behavior."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
import tempfile
import cv2
import numpy as np
import imageio_ffmpeg

HAND_HASH = 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'
MODEL_SHA256 = '66523d4f3b9fce25b82292ed7326459f43416e94efc40436b745636d84bcc0a1'
CONF = 0.45
SAMPLE_FPS = 4.0


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def preprocess(frame):
    h, w = frame.shape[:2]
    scale = min(640/w, 640/h)
    nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
    left, top = round((640-nw)/2-0.1), round((640-nh)/2-0.1)
    canvas = np.full((640,640,3), 114, dtype=np.uint8)
    canvas[top:top+nh,left:left+nw] = cv2.resize(frame,(nw,nh))
    rgb = cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2,0,1)[None].astype(np.float32)/255.)
    return tensor,(w,h,nw,nh,left,top)


def decode(rows, geometry):
    w,h,nw,nh,left,top = geometry
    out=[]
    for row in rows:
        if len(row)!=6 or not np.isfinite(row).all():
            raise ValueError('Invalid phone detector output')
        x1,y1,x2,y2,score,cid = map(float,row)
        if not 0 <= score <= 1 or abs(cid)>1e-5:
            raise ValueError('Unexpected detection class or score')
        if score < CONF:
            continue
        x1,x2 = np.clip([(x1-left)*w/nw,(x2-left)*w/nw],0,w)
        y1,y2 = np.clip([(y1-top)*h/nh,(y2-top)*h/nh],0,h)
        if x2>x1 and y2>y1:
            out.append({'xyxy':[round(float(v),2) for v in (x1,y1,x2,y2)], 'object_score':round(score,4)})
    return out


class YOLO26sPhoneDetector:
    def __init__(self, path):
        if sha256_file(path)!=MODEL_SHA256:
            raise RuntimeError('Selected local best.pt hash mismatch')
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(2)
        self.torch=torch
        self.model=YOLO(str(path),task='detect')
        if self.model.names!={0:'cell phone'}:
            raise RuntimeError('Unexpected phone model classes')
    def detect(self,frame):
        tensor,geom=preprocess(frame)
        pred=self.model.predict(source=self.torch.from_numpy(tensor),device='cpu',imgsz=640,conf=CONF,rect=False,max_det=300,verbose=False)[0]
        return decode(pred.boxes.data.cpu().numpy(),geom)


def overlay(source, annotated, output, report_path, expected, model_hash, support):
    if not 1<=expected<=240 or output.exists() or report_path.exists():
        raise ValueError('Invalid frame limit or existing output')
    if len({p.resolve() for p in (source,annotated,output,report_path)})!=4:
        raise ValueError('Input and output paths must differ')
    cv2.setNumThreads(1)
    a,b=cv2.VideoCapture(str(source)),cv2.VideoCapture(str(annotated))
    records=[]; times=[]; proc=None
    try:
        if not a.isOpened() or not b.isOpened(): raise RuntimeError('Cannot open source or annotated video')
        fps=float(a.get(cv2.CAP_PROP_FPS)); bfps=float(b.get(cv2.CAP_PROP_FPS))
        w=int(a.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(a.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps<=0 or abs(fps-bfps)>0.5 or not 0<w<=1920 or not 0<h<=1080 or w%2 or h%2:
            raise ValueError('Invalid or incompatible source dimensions/FPS')
        stride=max(1,math.ceil(fps/SAMPLE_FPS))
        with tempfile.TemporaryDirectory(prefix='dm_phone_encode_',dir=output.parent) as td:
            temp=Path(td)/'combined.mp4'
            with (Path(td)/'ffmpeg.log').open('wb') as log:
                proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-nostdin','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',f'{fps:.8f}','-i','pipe:0','-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)],stdin=subprocess.PIPE,stderr=log)
                try:
                    for i in range(expected):
                        ok,raw=a.read(); ok2,frame=b.read()
                        if not ok or not ok2 or raw.shape!=(h,w,3) or frame.shape!=(h,w,3):
                            raise RuntimeError(f'Source/annotation frame mismatch at {i}')
                        if i%stride==0:
                            r=support[i]; boxes=r['phone_boxes']; times.append(r['phone_ms'])
                            if abs(r['source_time_s']-i/fps)>1e-4: raise RuntimeError('Sample timestamp mismatch')
                            records.append(r)
                            for box in boxes:
                                x1,y1,x2,y2=map(round,box['xyxy'])
                                near=box in r['near_phone_boxes']
                                color=(0,220,0) if near else (0,165,255)
                                cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                                cv2.putText(frame,f"Phone? {box['object_score']:.2f}",(max(0,x1),max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,0.5,color,1,cv2.LINE_AA)
                            if r['sustained_visual_candidate']: label='SUSTAINED HAND-PHONE CANDIDATE'
                            elif r['near_phone_boxes']: label='HAND NEAR PHONE CANDIDATE'
                            elif boxes: label='PHONE CANDIDATE - HAND UNCONFIRMED'
                            else: label='NO PHONE CANDIDATE'
                        else:
                            # Do not repeat stale boxes as fresh observations.
                            label='PHONE OBJECT: NOT SAMPLED'
                        (tw,th),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.5,1)
                        y=max(th+4,h-32)
                        cv2.rectangle(frame,(0,y-th-4),(min(w,tw+8),min(h,y+5)),(16,20,27),-1)
                        cv2.putText(frame,label,(4,y),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255),1,cv2.LINE_AA)
                        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                    if b.read()[0]: raise RuntimeError('Annotated input contains excess frames')
                finally:
                    if proc.stdin and not proc.stdin.closed: proc.stdin.close()
                    try: code=proc.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        proc.kill(); proc.wait(); raise
                if code!=0: raise RuntimeError('H.264 encoding failed')
            probe=cv2.VideoCapture(str(temp)); count=0
            try:
                while probe.read()[0]: count+=1
            finally: probe.release()
            if count!=expected or not 0<temp.stat().st_size<=100*1024*1024: raise RuntimeError('Combined video output validation failed')
            result={'model':'YOLO26s V3','model_sha256':model_hash,'source_video_sha256':sha256_file(source),'annotated_video_sha256':sha256_file(temp),'source_frames':expected,'source_fps':fps,'confidence_threshold':CONF,'sampling_stride':stride,'sampled_frames':len(records),'frames_with_candidates':sum(bool(r['phone_boxes']) for r in records),'mean_prediction_ms':round(float(np.mean(times)),2),'phone_object_status':'EXPERIMENTAL_CANDIDATES','phone_use_confirmed':False,'vehicle_motion':'UNKNOWN','driver_association':'NOT_ESTABLISHED','hand_proximity':'EXPERIMENTAL_VISUAL_EVIDENCE','hand_model_sha256':HAND_HASH,'near_hand_frames':sum(bool(r['near_phone_boxes']) for r in records),'sustained_visual_frames':sum(r['sustained_visual_candidate'] for r in records),'phone_frames_hand_unassessed':sum(r['status']=='HAND_NOT_VISIBLE_OR_UNASSESSED' for r in records),'mean_hand_ms':round(float(np.mean([r['hand_ms'] for r in records])),2),'temporal_policy':{'min_duration_s':0.75,'min_samples':3,'max_gap_s':0.5,'min_box_iou':0.2},'records':records}
            temp.rename(output)
            report_path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    finally:
        a.release(); b.release()
    return result


def collect(source, expected, detector):
    cap=cv2.VideoCapture(str(source)); rows=[]
    try:
        if not cap.isOpened(): raise RuntimeError('Cannot open source')
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps<=0: raise ValueError('Invalid FPS')
        stride=max(1,math.ceil(fps/SAMPLE_FPS))
        for i in range(expected):
            ok,frame=cap.read()
            if not ok: raise RuntimeError(f'Source decode failed at {i}')
            if i%stride==0:
                t=time.perf_counter(); boxes=detector.detect(frame)
                rows.append({'frame_index':i,'source_time_s':i/fps,'phone_boxes':boxes,'phone_ms':round((time.perf_counter()-t)*1000,2)})
    finally: cap.release()
    return {'source_video_sha256':sha256_file(source),'source_fps':fps,'source_frames':expected,'records':rows}


def main():
    p=argparse.ArgumentParser()
    for name in ('video','annotated','output','report','model','hand-model','hand-python'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--frames',type=int,required=True); a=p.parse_args()
    if not 1<=a.frames<=240 or a.output.exists() or a.report.exists(): raise ValueError('Invalid output or frame limit')
    if sha256_file(a.hand_model)!=HAND_HASH: raise RuntimeError('Hand model hash mismatch')
    cv2.setNumThreads(1)
    detector=YOLO26sPhoneDetector(a.model)
    raw=collect(a.video,a.frames,detector)
    del detector
    with tempfile.TemporaryDirectory(prefix='dm_hand_',dir=a.output.parent) as td:
        inp=Path(td)/'raw.json'; out=Path(td)/'hand.json'
        inp.write_text(json.dumps(raw,allow_nan=False),encoding='utf-8')
        subprocess.run([str(a.hand_python),str(Path(__file__).resolve().parent/'VS_P2_K20_Hand_Worker.py'),'--video',str(a.video),'--raw',str(inp),'--output',str(out),'--hand-model',str(a.hand_model)],check=True,timeout=90)
        data=json.loads(out.read_text(encoding='utf-8'))
        if data['source_video_sha256']!=raw['source_video_sha256'] or data['hand_model_sha256']!=HAND_HASH or len(data['records'])!=len(raw['records']): raise RuntimeError('Hand evidence mismatch')
        for original,enriched in zip(raw['records'],data['records']):
            if any(enriched[k]!=v for k,v in original.items()): raise RuntimeError('Phone evidence changed')
        support={r['frame_index']:r for r in data['records']}
        report=overlay(a.video,a.annotated,a.output,a.report,a.frames,MODEL_SHA256,support)
    print('Combined video:',report['source_frames'],'frames; phone samples:',report['sampled_frames'],'hand-supported:',report['near_hand_frames'],'sustained:',report['sustained_visual_frames'])

if __name__=='__main__': main()
