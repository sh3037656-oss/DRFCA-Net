import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from release_api import make_model
import torch

class ModelSmokeTest(unittest.TestCase):
    def test_shape_and_counts(self):
        torch.set_num_threads(2)
        for scale,base_count,fca_count in [(2,1467724,1521920),(3,1476379,1539230),(4,1488496,1563464)]:
            for kind,expected in [('base',base_count),('fca',fca_count)]:
                with self.subTest(scale=scale,kind=kind):
                    m=make_model(scale,kind).eval();self.assertEqual(sum(p.numel() for p in m.parameters()),expected)
                    with torch.inference_mode():y=m(torch.rand(1,3,20,20))
                    self.assertEqual(tuple(y.shape),(1,3,20*scale,20*scale));self.assertTrue(torch.isfinite(y).all())
    def test_zero_initialization(self):
        m=make_model(4).eval()
        with torch.inference_mode():
            x=torch.rand(1,3,20,20);self.assertTrue(torch.equal(m(x),m.base(x)))
if __name__=='__main__':unittest.main()
