import tempfile, unittest
from pathlib import Path
import torch
from experiments.warp_validation.validate_warps import common_comparison_mask, load_roma_cache, overall_verdict, pair_gate
class WarpValidationTests(unittest.TestCase):
    def cache(self,path,pair=(0,1),size=(3,4)):
        torch.save({"pair":pair,"eval_size":size,"flow":torch.zeros(2,*size),"certainty":torch.ones(*size)},path)
    def test_pair_direction(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"f.pt"; self.cache(p,pair=(1,0))
            with self.assertRaisesRegex(ValueError,"pair"): load_roma_cache(p,(0,1),(3,4))
    def test_resolution(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"f.pt"; self.cache(p)
            with self.assertRaisesRegex(ValueError,"eval_size"): load_roma_cache(p,(0,1),(6,8))
    def test_common_mask(self):
        w=torch.ones(1,1,2,3); c=torch.ones_like(w); f=torch.zeros(1,2,2,3)
        w[...,0,0]=0; c[...,0,1]=.4; f[:,0,1,2]=2
        got=common_comparison_mask(w,f,c,.5); expected=torch.ones_like(w,dtype=torch.bool)
        expected[...,0,0]=expected[...,0,1]=expected[...,1,2]=False; torch.testing.assert_close(got,expected)
    def test_pair_gate(self):
        v={"rgb_l1":1.,"edge_l1":1.}; good={"rgb_l1":.8,"edge_l1":.9}; bad={"rgb_l1":.8,"edge_l1":1.1}
        self.assertTrue(pair_gate(.2,v,good)["accepted"]); self.assertFalse(pair_gate(.2,v,bad)["accepted"]); self.assertFalse(pair_gate(.05,v,good)["accepted"])
    def test_overall_gate(self):
        def row(safe=True): return {"gate":{"coverage_ok":True,"rgb_10pct_ok":True,"edge_ok":True,"not_worse_5pct":safe}}
        self.assertTrue(overall_verdict([row() for _ in range(8)])["passed"])
        self.assertFalse(overall_verdict([row() for _ in range(7)]+[row(False)])["passed"])
if __name__=="__main__": unittest.main()
