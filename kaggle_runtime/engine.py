# DriverMonitor Standalone Inference Engine
# Auto-generated during Milestone E1 / DM11 Packaging
import os
import json
import math
from pathlib import Path
from collections import deque
import numpy as np
import pandas as pd
import joblib

class DriverMonitorEventEngine:
    def __init__(self, policy, yawn_model, drowsiness_model):
        self.policy = policy
        self.yawn_model = yawn_model
        self.drowsiness_model = drowsiness_model
        
        # Configuration parameters
        self.ear_close = policy['eye_closure']['ear_close_threshold']
        self.ear_open = policy['eye_closure']['ear_open_threshold']
        self.min_blink_s = policy['eye_closure']['min_blink_duration_s']
        self.max_blink_s = policy['eye_closure']['max_blink_duration_s']
        self.prolonged_s = policy['eye_closure']['prolonged_closure_threshold_s']
        self.microsleep_s = policy['eye_closure']['microsleep_alarm_threshold_s']
        
        self.max_gap_s = policy['temporal_resilience']['max_valid_frame_gap_s']
        self.mirror_max_s = policy['head_pose']['max_mirror_check_duration_s']
        self.distraction_thresh_s = policy['head_pose']['sustained_distraction_threshold_s']
        self.drowsiness_win_s = policy['temporal_drowsiness']['window_duration_s']
        
        # Streaming State trackers
        self.last_t = None
        self.eye_state = 'OPEN'
        self.closure_start_t = None
        self.prolonged_logged = False
        self.diverted_start_t = None
        self.active_distraction_alert = False
        self.mouth_history = deque(maxlen=60)
        self.yawn_start_t = None
        self.yawn_active = False
        self.window_history = deque()
        self.events = []
        self.completed_blinks = 0
        self.completed_prolonged = 0
        self.completed_yawns = 0

    def reset(self, reason='GAP_RESET'):
        self.eye_state = 'OPEN'
        self.closure_start_t = None
        self.prolonged_logged = False
        self.diverted_start_t = None
        self.active_distraction_alert = False
        self.yawn_start_t = None
        self.yawn_active = False
        self.mouth_history.clear()
        if reason == 'SCENE_CUT':
            self.window_history.clear()

    def process_frame(self, t, left_ear=np.nan, right_ear=np.nan, mar=np.nan, 
                      yaw_deg=np.nan, pitch_deg=np.nan, face_detected=True, eye_assessable=True):
        if self.last_t is not None and (t - self.last_t) > self.max_gap_s:
            self.reset(reason='GAP_RESET')
            self.events.append({'type': 'TRACKER_RESET', 'timestamp_s': t, 'reason': f'GAP_{t - self.last_t:.2f}S'})
        self.last_t = t

        if not face_detected:
            self.reset(reason='FACE_LOST')
            return self._build_unassessable(t, 'TARGET_FACE_NOT_DETECTED')

        if not eye_assessable or (pd.isna(left_ear) and pd.isna(right_ear)):
            self.eye_state = 'UNABLE_TO_ASSESS'
            self.closure_start_t = None
            ear = np.nan
            eye_status = 'UNABLE_TO_ASSESS'
        else:
            if not pd.isna(left_ear) and not pd.isna(right_ear):
                ear = (left_ear + right_ear) / 2.0
            elif not pd.isna(left_ear):
                ear = left_ear
            else:
                ear = right_ear
            eye_status = 'ASSESSABLE'

        frame_event = 'NONE'
        is_blink_event = False
        is_prolonged_event = False

        if eye_status == 'ASSESSABLE':
            if self.eye_state in ['OPEN', 'UNABLE_TO_ASSESS']:
                if ear < self.ear_close:
                    self.eye_state = 'CLOSED'
                    self.closure_start_t = t
                    self.prolonged_logged = False
            elif self.eye_state == 'CLOSED':
                closure_dur = t - self.closure_start_t
                if ear > self.ear_open:
                    if self.min_blink_s <= closure_dur <= self.max_blink_s:
                        frame_event = 'BLINK'
                        is_blink_event = True
                        self.completed_blinks += 1
                        self.events.append({'type': 'BLINK', 'start_s': self.closure_start_t, 'end_s': t, 'duration_s': closure_dur})
                    elif closure_dur > self.prolonged_s:
                        frame_event = 'PROLONGED_CLOSURE_COMPLETED'
                    self.eye_state = 'OPEN'
                    self.closure_start_t = None
                    self.prolonged_logged = False
                else:
                    if closure_dur >= self.prolonged_s and not self.prolonged_logged:
                        frame_event = 'PROLONGED_CLOSURE'
                        is_prolonged_event = True
                        self.completed_prolonged += 1
                        self.prolonged_logged = True
                        self.events.append({'type': 'PROLONGED_CLOSURE', 'start_s': self.closure_start_t, 'ongoing_s': closure_dur})
                    elif closure_dur >= self.microsleep_s and frame_event == 'NONE':
                        frame_event = 'MICROSLEEP_ALARM'

        is_forward = (-15.0 <= yaw_deg <= 15.0) and (-15.0 <= pitch_deg <= 10.0)
        is_mirror = ((-45.0 <= yaw_deg < -15.0) or (15.0 < yaw_deg <= 45.0)) and (-20.0 <= pitch_deg <= 15.0)

        if is_forward:
            attention_state = 'FORWARD_ROAD_ATTENTION'
            self.diverted_start_t = None
            self.active_distraction_alert = False
        elif is_mirror:
            if self.diverted_start_t is None:
                self.diverted_start_t = t
            mirror_dur = t - self.diverted_start_t
            if mirror_dur <= self.mirror_max_s:
                attention_state = 'BRIEF_MIRROR_CHECK'
            else:
                attention_state = 'SUSTAINED_DISTRACTION'
                if not self.active_distraction_alert:
                    self.events.append({'type': 'SUSTAINED_DISTRACTION', 'start_s': self.diverted_start_t, 'trigger_t': t})
                    self.active_distraction_alert = True
        else:
            if self.diverted_start_t is None:
                self.diverted_start_t = t
            divert_dur = t - self.diverted_start_t
            if divert_dur > self.distraction_thresh_s:
                attention_state = 'SUSTAINED_DISTRACTION'
                if not self.active_distraction_alert:
                    self.events.append({'type': 'SUSTAINED_DISTRACTION', 'start_s': self.diverted_start_t, 'trigger_t': t})
                    self.active_distraction_alert = True
            else:
                attention_state = 'DIVERTED_ATTENTION'

        if not pd.isna(mar):
            self.mouth_history.append(mar)
            if mar >= 0.55:
                if self.yawn_start_t is None:
                    self.yawn_start_t = t
                elif (t - self.yawn_start_t) >= 1.50 and not self.yawn_active:
                    self.yawn_active = True
                    self.completed_yawns += 1
                    self.events.append({'type': 'YAWN_DETECTED', 'start_s': self.yawn_start_t, 'detected_s': t})
            else:
                if self.yawn_active:
                    self.yawn_active = False
                self.yawn_start_t = None

        self.window_history.append((t, ear, eye_status == 'ASSESSABLE', pitch_deg, mar, is_blink_event, is_prolonged_event))
        while self.window_history and (t - self.window_history[0][0]) > self.drowsiness_win_s:
            self.window_history.popleft()

        history_span = t - self.window_history[0][0] if self.window_history else 0.0
        if history_span < self.drowsiness_win_s * 0.90:
            drowsiness_status = 'INSUFFICIENT_HISTORY'
            drowsiness_state = 'WARMUP'
            drowsiness_prob = np.nan
            perclos_80 = np.nan
        else:
            valid_win = [r for r in self.window_history if r[2] and not pd.isna(r[1])]
            coverage = len(valid_win) / len(self.window_history)
            if coverage >= 0.60:
                win_ears = [r[1] for r in valid_win]
                perclos_80 = sum(1 for e in win_ears if e < 0.20) / len(win_ears)
                blink_count = sum(1 for r in self.window_history if r[5])
                prolonged_count = sum(1 for r in self.window_history if r[6])
                win_mars = [r[4] for r in valid_win if not pd.isna(r[4])]
                mean_mar = np.mean(win_mars) if win_mars else 0.15
                win_pitches = [r[3] for r in valid_win if not pd.isna(r[3])]
                pitch_std = float(np.std(win_pitches)) if len(win_pitches) > 1 else 1.0
                X_win = np.array([[perclos_80, float(blink_count), float(prolonged_count), float(mean_mar), float(pitch_std)]])
                prob = self.drowsiness_model.predict_proba(X_win)[0, 1]
                drowsiness_prob = float(prob)
                drowsiness_state = 'DROWSY' if drowsiness_prob >= 0.50 else 'ALERT'
                drowsiness_status = 'VALID'
            else:
                drowsiness_status = 'UNABLE_TO_ASSESS'
                drowsiness_state = 'UNKNOWN'
                drowsiness_prob = np.nan
                perclos_80 = np.nan

        return {
            'timestamp_s': t,
            'assessable': True,
            'eye_state': self.eye_state,
            'ear': ear,
            'eye_event': frame_event,
            'attention_state': attention_state,
            'yaw_deg': yaw_deg,
            'pitch_deg': pitch_deg,
            'yawn_active': self.yawn_active,
            'drowsiness_status': drowsiness_status,
            'drowsiness_state': drowsiness_state,
            'drowsiness_prob': drowsiness_prob,
            'perclos_80': perclos_80,
            'phone_state': 'MODEL_UNAVAILABLE'
        }

    def _build_unassessable(self, t, reason):
        return {
            'timestamp_s': t,
            'assessable': False,
            'eye_state': 'UNABLE_TO_ASSESS',
            'ear': np.nan,
            'eye_event': 'NONE',
            'attention_state': 'UNABLE_TO_ASSESS',
            'yaw_deg': np.nan,
            'pitch_deg': np.nan,
            'yawn_active': False,
            'drowsiness_status': 'UNABLE_TO_ASSESS',
            'drowsiness_state': 'UNKNOWN',
            'drowsiness_prob': np.nan,
            'perclos_80': np.nan,
            'phone_state': 'MODEL_UNAVAILABLE',
            'unassessable_reason': reason
        }

def load_drivermonitor_runtime(bundle_dir='bundle'):
    p_dir = Path(bundle_dir)
    with open(p_dir / 'configs/event_policy.json', 'r') as f:
        policy = json.load(f)
    yawn_m = joblib.load(p_dir / 'models/yawn_model.joblib')
    drowsy_m = joblib.load(p_dir / 'models/drowsiness_baseline.joblib')
    return DriverMonitorEventEngine(policy, yawn_m, drowsy_m)
