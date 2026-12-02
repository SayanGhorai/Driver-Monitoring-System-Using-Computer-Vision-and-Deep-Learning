"""Targeted C7 integration checks; no model inference or Streamlit server needed."""
import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from VS_D2_05_C7_Evidence import EyeEvidence, annotation_lines

ROOT = Path(__file__).resolve().parent
# Synthetic configuration matches the frozen policy. No research artifacts required.
CONFIG = {'eye_geometry': {'left_eye_indices':[362,385,387,263,373,380],
                           'right_eye_indices':[33,160,158,133,153,144],
                           'feature_names':['left_ear','right_ear','mean_ear','ear_difference'],
                           'coordinate_system':'IMAGE_PIXEL_COORDINATES'},
          'temporal_policy':{'ear_threshold':.135,'prolonged_closure_s':.5,'long_closure_s':1.5,
                             'perclos_window_s':60.,'minimum_valid_coverage':.6,'perclos_candidate_threshold':.2,
                             'blink_min_s':.08,'blink_max_s':.4},
          'runtime_safeguards':{'maximum_timestamp_gap_s':.5}}

def face(ear, offset=0):
    points = [SimpleNamespace(x=.5,y=.5) for _ in range(478)]
    for ids,cx in [(CONFIG['eye_geometry']['left_eye_indices'],.65),(CONFIG['eye_geometry']['right_eye_indices'],.35)]:
        for idx,(x,y) in zip(ids,[(-20,0),(-10,-20*ear),(10,-20*ear),(20,0),(10,20*ear),(-10,20*ear)]):
            points[idx] = SimpleNamespace(x=cx+x/200+offset,y=.5+y/100)
    return points

class Tests(unittest.TestCase):
    def setUp(self):
        self.e = EyeEvidence(CONFIG,10.)
        self.frame = np.zeros((100,200,3),dtype=np.uint8)
    def observe(self,ear,frame=None):
        return self.e.observe(self.frame if frame is None else frame,[face(ear)])
    def report(self):
        return self.e.report('source','model','video','test')
    def test_open_and_closed(self):
        self.assertEqual(self.observe(.25)['eye_state'],'OPEN')
        self.assertEqual(self.observe(.10)['eye_state'],'CLOSED')
    def test_eof_event(self):
        self.observe(.25)
        for _ in range(17): self.observe(.10)
        r=self.report()
        self.assertEqual((r['prolonged_candidates'],r['long_candidates']),(1,1))
        self.assertEqual(r['events'][0]['end_reason'],'SEGMENT_END')
        self.assertTrue(r['events'][0]['boundary_uncertain'])
        self.assertEqual(r['perclos_status'],'INSUFFICIENT_DURATION')
    def test_unknown_interrupts(self):
        for _ in range(7): self.observe(.1)
        r=self.e.observe(self.frame,[])
        self.assertEqual(r['eye_state'],'UNKNOWN')
        self.assertEqual(self.observe(.1)['observed_closure_s'],0)
        self.assertEqual(self.report()['events'][0]['end_reason'],'UNKNOWN')
    def test_cut_interrupts(self):
        for _ in range(7): self.observe(.1)
        r=self.observe(.1,np.full_like(self.frame,255))
        self.assertEqual(r['reset_reason'],'SCENE_CHANGE')
        self.assertEqual(r['observed_closure_s'],0)
        self.assertEqual(self.report()['events'][0]['end_reason'],'SCENE_CHANGE')
    def test_geometry_outside(self):
        r=self.e.observe(self.frame,[face(.1,offset=1.)])
        self.assertEqual(r['eye_state'],'UNKNOWN')
        self.assertEqual(r['quality_reason'],'EYE_LANDMARK_OUTSIDE_IMAGE')
    def test_multiple_faces(self):
        self.assertEqual(self.e.observe(self.frame,[face(.1),face(.1)])['eye_state'],'UNKNOWN')
    def test_perclos_full_window(self):
        for i in range(601): self.observe(.1 if i<150 else .25)
        r=self.report()
        self.assertEqual(r['perclos_status'],'AVAILABLE')
        self.assertAlmostEqual(r['perclos_last_fraction'],.25)
        self.assertFalse(r['safety_assessment'])
        self.assertFalse(r['blink_count_reported'])
        json.dumps(r,allow_nan=False)
    def test_overlay_labels(self):
        row=self.observe(.25)
        lines=annotation_lines(row)
        self.assertIn('candidate',lines[0])
        self.assertIn('N/A',lines[2])
    def test_source_syntax(self):
        for name in ['VS_C7_DriverMonitor_App.py','VS_C7_Annotated_Video.py','VS_D2_05_C7_Evidence.py']:
            ast.parse((ROOT/name).read_text(encoding='utf-8-sig'))

if __name__=='__main__': unittest.main(verbosity=2)
