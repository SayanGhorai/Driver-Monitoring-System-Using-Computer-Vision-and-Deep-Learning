"""Local visual evidence experiment; no driver association or safety inference."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import argparse, hashlib, json, math, time
from VS_P2_Phone_Visual_Evidence import Box, HandPoints, observe_visual, MediaPipeHandDetector

MIN_DURATION = .75
MAX_GAP = .5
MIN_COUNT = 3
MIN_IOU = .2

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def iou(a,b):
    x,y,X,Y = a['xyxy']; u,v,U,V = b['xyxy']
    inter = max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v))
    union = (X-x)*(Y-y)+(U-u)*(V-v)-inter
    return inter/union if union>0 else 0.

class VisualStreak:
    def __init__(self):
        self.last_t=None; self.clear()
    def clear(self):
        self.box=None; self.start=None; self.count=0
    def step(self,t,near):
        if not math.isfinite(t) or t<0 or (self.last_t is not None and t<=self.last_t):
            raise ValueError('Invalid timestamps')
        if self.last_t is not None and t-self.last_t>MAX_GAP: self.clear()
        self.last_t=t
        if not near:
            self.clear(); return False
        matches=[b for b in near if self.box is not None and iou(b,self.box)>=MIN_IOU]
        if not matches:
            self.clear(); self.start=t
        self.box=max(matches or near,key=lambda b:b['object_score'])
        self.count+=1
        return self.count>=MIN_COUNT and t-self.start>=MIN_DURATION-1e-8

def assess(boxes,hands):
    if not boxes: return 'NO_PHONE_CANDIDATE', []
    if not hands: return 'HAND_NOT_VISIBLE_OR_UNASSESSED', []
    near=[]
    for b in boxes:
        result=observe_visual([Box(*b['xyxy'],b['object_score'])],hands)
        if result['hand_near_phone'] is True: near.append(b)
    return ('HAND_NEAR_PHONE_CANDIDATE' if near else 'NO_NEAR_FINGERTIP_OBSERVED'),near

def self_test():
    b={'xyxy':[10,10,40,50],'object_score':.6}; far={'xyxy':[90,90,120,120],'object_score':.6}
    assert assess([b],[HandPoints(((20.,20.),))])[1]==[b]
    assert not assess([b],[HandPoints(((200.,200.),))])[1]
    assert assess([b],[])[0]=='HAND_NOT_VISIBLE_OR_UNASSESSED'
    assert assess([],[])[0]=='NO_PHONE_CANDIDATE'
    g=VisualStreak(); assert [g.step(t,[b]) for t in (0,.25,.5,.75)]==[False,False,False,True]
    assert not g.step(1.,[]); assert not g.step(1.25,[b]); assert not g.step(2.,[b]); assert not g.step(2.25,[far])
    print('Geometry and temporal smoke tests: PASS')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--hand-model',type=Path,required=True); a=p.parse_args()
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    root=Path(__file__).resolve().parent
    inputs=json.loads((root/'P2_K19_C5_Evidence.json').read_text(encoding='utf-8'))
    self_test()
    print('Hand model SHA256:',sha(a.hand_model))
    out=root/'Kaggle dataset'/'DriverMonitor_Phone_P2_K12_Handoff'/('P2_K19_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    out.mkdir(parents=False,exist_ok=False)
    summaries=[]
    for name,report in inputs.items():
        path=root/'sample_videos'/name
        if sha(path)!=report['source_video_sha256']: raise RuntimeError(f'Video differs from saved C5 evidence: {name}')
        records=report['records']; assert len(records)==30
        cap=cv2.VideoCapture(str(path)); hand=None; rows=[]; tiles=[]; gate=VisualStreak()
        try:
            if not cap.isOpened(): raise RuntimeError(f'Cannot open {name}')
            fps=cap.get(cv2.CAP_PROP_FPS)
            assert abs(fps-report['source_fps'])<.01
            hand=MediaPipeHandDetector(a.hand_model)
            # Read consecutive frames so saved frame indices remain aligned.
            cursor=0
            for r in records:
                i=r['frame_index']; t=i/fps
                assert i>=cursor and abs(t-r['source_time_s'])<1e-4
                while cursor<=i:
                    ok,frame=cap.read(); cursor+=1
                    if not ok: raise RuntimeError(f'Video decode failed at {cursor-1}')
                start=time.perf_counter(); hands=hand.detect(frame,t); ms=(time.perf_counter()-start)*1000
                boxes=r['phone_boxes']; status,near=assess(boxes,hands); sustained=gate.step(t,near)
                rows.append({'frame_index':i,'source_time_s':t,'phone_boxes':boxes,'hand_count':len(hands),'near_phone_boxes':near,'status':status,'sustained_visual_candidate':sustained,'hand_ms':round(ms,2)})
                if boxes:
                    pic=frame.copy()
                    for b in boxes:
                        x,y,X,Y=map(round,b['xyxy']); color=(0,220,0) if b in near else (0,165,255)
                        cv2.rectangle(pic,(x,y),(X,Y),color,2)
                    for h in hands:
                        for x,y in h.fingertips:
                            if math.isfinite(x) and math.isfinite(y) and 0<=x<pic.shape[1] and 0<=y<pic.shape[0]: cv2.circle(pic,(round(x),round(y)),4,(255,255,0),-1)
                    h,w=pic.shape[:2]; s=min(440/w,260/h); pic=cv2.resize(pic,(max(1,round(w*s)),max(1,round(h*s))))
                    tile=np.zeros((310,460,3),np.uint8); h,w=pic.shape[:2]; tile[44:44+h,(460-w)//2:(460-w)//2+w]=pic
                    cv2.putText(tile,f'{t:.2f}s | near={len(near)} | sustained={sustained}',(5,19),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),1)
                    cv2.putText(tile,status,(5,37),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1)
                    tiles.append(tile)
        finally:
            cap.release()
            if hand is not None: hand.close()
        if tiles:
            while len(tiles)%3: tiles.append(np.zeros_like(tiles[0]))
            sheet=np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)])
            if not cv2.imwrite(str(out/(Path(name).stem+'_Hand_Review.jpg')),sheet): raise RuntimeError('Sheet write failed')
        summary={'video':name,'sampled_frames':len(rows),'raw_phone_frames':sum(bool(r['phone_boxes']) for r in rows),'near_hand_frames':sum(bool(r['near_phone_boxes']) for r in rows),'sustained_visual_frames':sum(r['sustained_visual_candidate'] for r in rows),'phone_frames_hand_unassessed':sum(r['status']=='HAND_NOT_VISIBLE_OR_UNASSESSED' for r in rows),'mean_hand_ms':round(sum(r['hand_ms'] for r in rows)/len(rows),2),'status_counts':dict(Counter(r['status'] for r in rows))}
        print(json.dumps(summary,indent=2),flush=True); summaries.append({'summary':summary,'records':rows})
    (out/'P2_K19_Hand_Temporal_Report.json').write_text(json.dumps({'phase':'P2-K19','hand_model_sha256':sha(a.hand_model),'min_duration_s':MIN_DURATION,'max_gap_s':MAX_GAP,'min_samples':MIN_COUNT,'min_iou':MIN_IOU,'videos':summaries,'phone_use_confirmed':False,'driver_association':'NOT_ESTABLISHED','vehicle_motion':'UNKNOWN'},indent=2,allow_nan=False),encoding='utf-8')
    print('P2-K19 HAND EVIDENCE PILOT: EXECUTION PASS')
    print('YOLO inference repeated: NO | Existing app/models modified: NO')
    print('Output folder:',out)
if __name__=='__main__': main()
