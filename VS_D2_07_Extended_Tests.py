from pathlib import Path
import ast, io, json, unittest, zipfile
from VS_D2_07_Extended import frame_budget, pack_result
ROOT=Path(__file__).resolve().parent
class Tests(unittest.TestCase):
    def test_budget_25(self): self.assertEqual(frame_budget(25,90),2251)
    def test_budget_30(self): self.assertEqual(frame_budget(30,90),2701)
    def test_sixty_endpoint(self): self.assertEqual(frame_budget(25,60),1501)
    def test_fractional_fps_endpoint(self): self.assertGreaterEqual((frame_budget(29.97,60)-1)/29.97,60)
    def test_invalid_fps(self):
        for fps in [0,14,31,float('nan')]:
            with self.assertRaises(ValueError): frame_budget(fps,90)
    def test_invalid_seconds(self):
        with self.assertRaises(ValueError): frame_budget(25,120)
    def test_zip(self):
        with zipfile.ZipFile(io.BytesIO(pack_result(b'example',{'phone_status':'NOT_ASSESSED'}))) as z:
            self.assertIsNone(z.testzip()); self.assertEqual(z.read('d2_extended_annotated.mp4'),b'example')
            self.assertFalse(json.loads(z.read('manifest.json'))['original_video_included'])
    def test_syntax(self):
        for name in ['VS_C8_DriverMonitor_App.py','VS_C8_Extended_Annotated.py','VS_D2_07_Extended.py']:
            ast.parse((ROOT/name).read_text(encoding='utf-8-sig'))
if __name__=='__main__': unittest.main(verbosity=2)
