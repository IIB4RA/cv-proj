"""Synthetic unit tests; no reef performance is inferred from these fixtures."""
import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from seed_protocol import CONFIGS, SEEDS, TIMING_PROTOCOL, metrics_for_image, summarize,capped_sample
from prior_correction import prior_weights
from compare_results import aggregate

class TestProtocol(unittest.TestCase):
    def test_metrics(self):
        ref=np.array([[0,1,2],[3,4,255]])
        cm,error=metrics_for_image(ref, np.array([[0,1,2],[3,4,0]]))
        np.testing.assert_array_equal(cm,np.eye(5))
        self.assertEqual(error,0)
        s,_,_=summarize(cm,[error],[0.4])
        self.assertEqual(s["mIoU5"],1)
        self.assertEqual(s["Mean_Dice"],1)
        self.assertEqual(s["total_valid_pixels"],5)
        self.assertEqual(s["healthy_within_5pp_percent"],100)
        with self.assertRaises(ValueError): metrics_for_image(ref,np.full(ref.shape,255))
    def test_prior(self):
        np.testing.assert_allclose(prior_weights([1]*5,[1]*5),np.ones(5))
        self.assertGreater(prior_weights([1]*5,[4,1,1,1,1])[0],1)
        with self.assertRaises(ValueError): prior_weights([0,1,1,1,1],[1]*5)
    def test_sampling(self):
        y=np.repeat(np.arange(5),20); X=np.arange(100).reshape(-1,1)
        x,a=capped_sample(X,y,42,3)
        np.testing.assert_array_equal(np.bincount(a),[3]*5)
        np.testing.assert_array_equal(x,capped_sample(X,y,42,3)[0])
        self.assertFalse(np.array_equal(x,capped_sample(X,y,123,3)[0]))
    def fixture(self,root,seed,value,method="random_forest",device="cpu"):
        folder=root/method/f"seed_{seed}"; folder.mkdir(parents=True,exist_ok=True)
        d=dict(method=method,seed=seed,config=CONFIGS[method],split="validation",n_training_images=1790,
               n_validation_images=170,identity={"test":"synthetic"},device=device,run_label="test",
               total_valid_pixels=50,timing_protocol=TIMING_PROTOCOL,mIoU5=value,Mean_Dice=value,
               healthy_coverage_error_pp=10,healthy_within_5pp_percent=20,seconds_per_image=1)
        (folder/"results_validation.json").write_text(json.dumps(d))
    def test_aggregation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/"out"; out.mkdir()
            for seed,value in zip(SEEDS,[0.2,0.3,0.4]):
                self.fixture(root,seed,value)
                s=aggregate(root,out)[0]
                if seed!=SEEDS[-1]: self.assertEqual(s["mIoU5_mean"],"")
            self.assertAlmostEqual(s["mIoU5_mean"],0.3)
            self.assertAlmostEqual(s["mIoU5_sd"],0.1)
            self.assertEqual(s["n_completed"],3)
            self.fixture(root,SEEDS[-1],0.4,device="other")
            self.assertEqual(aggregate(root,out)[0]["seconds_per_image_mean"],"")
            p=root/"random_forest"/f"seed_{SEEDS[-1]}"/"results_validation.json"
            d=json.loads(p.read_text()); d["config"]={}; p.write_text(json.dumps(d))
            with self.assertRaises(ValueError): aggregate(root,out)

if __name__=="__main__": unittest.main()
