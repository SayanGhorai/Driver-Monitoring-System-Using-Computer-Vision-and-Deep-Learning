"""C7 provisional eye-closure evidence, using the existing B3 landmark pass."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import cv2
import numpy as np
from VS_D2_02_Drowsiness_Runtime import DrowsinessRuntime
from VS_D2_04_Eye_Geometry_Adapter import EyeGeometryAdapter, CONFIG_PATH, MODEL_PATH


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


class EyeEvidence:
    def __init__(self, config, fps):
        self.config = config
        self.fps = fps
        self.adapter = EyeGeometryAdapter(config)
        self.runtime = DrowsinessRuntime(config)
        self.previous_image = None
        self.rows = []
        self.events = []
        self.active = None

    def observe(self, frame, faces):
        h, w = frame.shape[:2]
        i = len(self.rows)
        # A deliberately simple cut-candidate heuristic, not a validated scene detector.
        small = cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        cut = self.previous_image is not None and float(np.abs(small-self.previous_image).mean()) >= 64.0
        self.previous_image = small
        g = self.adapter.extract(faces, w, h)
        reason = 'VISIBILITY_UNVERIFIED'
        if g['geometry_valid']:
            eyes = [[(float(faces[0][k].x)*w, float(faces[0][k].y)*h) for k in ids]
                    for ids in (self.adapter.left_eye, self.adapter.right_eye)]
            if any(not (0 <= x < w and 0 <= y < h) for eye in eyes for x,y in eye):
                g['geometry_valid'] = False
                reason = 'EYE_LANDMARK_OUTSIDE_IMAGE'
            elif any(math.dist(eye[0], eye[3]) < 5 for eye in eyes):
                g['geometry_valid'] = False
                reason = 'EYE_GEOMETRY_TOO_SMALL'
        else:
            reason = 'INVALID_OR_AMBIGUOUS_GEOMETRY'
        out = self.runtime.update(i/self.fps, g['mean_ear'], geometry_valid=g['geometry_valid'],
                                  face_count=g['face_count'], eye_visibility_ok=None, scene_changed=cut)
        row = {k:v for k,v in out.items() if k != 'completed_event'}
        row.update(frame_idx=i, mean_ear=g['mean_ear'] if g['geometry_valid'] else None,
                   geometry_valid=g['geometry_valid'], face_count=g['face_count'], quality_reason=reason)
        # Close the prior candidate before starting a new one after an interruption.
        if self.active is not None and (out['reset_reason'] or out['eye_state'] != 'CLOSED'):
            self.finish_run(out['reset_reason'] or out['eye_state'])
        if out['eye_state'] == 'CLOSED':
            if self.active is None:
                self.active = dict(start_frame=i, start_s=i/self.fps,
                                   start_uncertain=(not self.rows or self.rows[-1]['eye_state'] != 'OPEN' or bool(out['reset_reason'])))
            self.active.update(end_frame=i, end_s=i/self.fps, observed_duration_s=out['observed_closure_s'],
                               prolonged=out['prolonged_closure'], long_closure=out['long_closure'])
        self.rows.append(row)
        return row

    def finish_run(self, reason):
        if self.active is not None:
            a = self.active
            if a['prolonged']:
                self.events.append({**a, 'end_reason':reason,
                                    'boundary_uncertain':a['start_uncertain'] or reason != 'OPEN'})
            self.active = None

    def report(self, source_sha, model_sha, annotated_sha, mp_version):
        self.finish_run('SEGMENT_END')
        counts = Counter(r['eye_state'] for r in self.rows)
        windows = [r for r in self.rows if r['perclos_status']=='AVAILABLE']
        return dict(stage='VS-C7-D2', source_video_sha256=source_sha, model_sha256=model_sha,
                    pre_phone_annotated_sha256=annotated_sha, mediapipe_version=mp_version,
                    frames_processed=len(self.rows), fps=self.fps, threshold=self.runtime.threshold,
                    eye_state_counts={k:counts[k] for k in ('OPEN','CLOSED','UNKNOWN')},
                    prolonged_candidates=len(self.events), long_candidates=sum(e['long_closure'] for e in self.events),
                    scene_reset_candidates=sum(r['reset_reason']=='SCENE_CHANGE' for r in self.rows),
                    perclos_status=self.rows[-1]['perclos_status'], perclos_available_frames=len(windows),
                    perclos_last_fraction=self.rows[-1]['closed_eye_fraction_proxy'],
                    perclos_last_coverage=self.rows[-1]['perclos_valid_coverage'],
                    timestamp_basis='NOMINAL_FPS', eye_visibility_independently_verified=False,
                    scene_detection_validated=False, physiological_drowsiness_validated=False,
                    driver_association_verified=False, safety_assessment=False, blink_count_reported=False,
                    scene_cut_heuristic='32x32 BGR mean absolute difference >= 64; unvalidated',
                    geometry_guard='Reject out-of-frame eyes or horizontal eye width below 5 pixels; not occlusion detection',
                    temporal_policy=self.config['temporal_policy'], events=self.events, rows=self.rows)


def load_evidence(fps, asset):
    cfg = json.loads(CONFIG_PATH.read_text(encoding='utf-8-sig'))
    digest = file_sha(asset)
    if digest != cfg['face_landmarker']['sha256'] or Path(asset).resolve() != MODEL_PATH.resolve():
        raise RuntimeError('D2 face asset mismatch')
    expected = {'ear_threshold':.135,'prolonged_closure_s':.5,'long_closure_s':1.5,'perclos_window_s':60.,'minimum_valid_coverage':.6,'perclos_candidate_threshold':.2}
    if any(cfg['temporal_policy'][k] != v for k,v in expected.items()):
        raise RuntimeError('D2 temporal policy mismatch')
    s = cfg['face_landmarker']
    if s['num_faces'] != 2 or any(s[k]!=.5 for k in ('min_face_detection_confidence','min_face_presence_confidence','min_tracking_confidence')):
        raise RuntimeError('D2 detector configuration mismatch')
    return EyeEvidence(cfg, fps), digest


def annotation_lines(row):
    label = row['indicator'].replace('_',' ')
    ear = 'N/A' if row['mean_ear'] is None else f"{row['mean_ear']:.3f}"
    return ('EYES (D2 candidate): '+row['eye_state']+' EAR '+ear,
            'D2: '+label,
            'PERCLOS: '+(f"{row['closed_eye_fraction_proxy']:.1%}" if row['perclos_status']=='AVAILABLE' else 'N/A')+' | visibility unverified')
