import json,tempfile,unittest
from pathlib import Path
import torch
from experiments.g2_reward.camera import fundamental,load_cameras
class G2CameraTests(unittest.TestCase):
    def test_identity_camera_epipolar_incidence(self):
        K=torch.tensor([[100.,0.,50.],[0.,100.,40.],[0.,0.,1.]])
        a=torch.eye(4); b=torch.eye(4); b[0,3]=1.
        F=fundamental(K,K,a,b)
        xs=torch.tensor([50.,40.,1.]); xt=torch.tensor([50.,40.,1.])
        self.assertLess(abs(float(xt@F@xs)),1e-5)
    def test_resize_intrinsics(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"t.json"
            p.write_text(json.dumps({"frames":[{"file_path":"./images/a.jpg","fl_x":100,"fl_y":120,"cx":50,"cy":40,"w":100,"h":80,"transform_matrix":torch.eye(4).tolist()}]}))
            K,_=load_cameras(p,["x/a.jpg"],(40,25))
            self.assertEqual(float(K[0,0,0]),25.); self.assertEqual(float(K[0,1,1]),60.)
    def test_missing_frame_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"t.json"; p.write_text('{"frames":[]}')
            with self.assertRaises(KeyError): load_cameras(p,["a.jpg"])
if __name__=="__main__": unittest.main()
