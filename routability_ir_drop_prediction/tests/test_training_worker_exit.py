import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

SCRIPT=pathlib.Path(__file__).resolve().parents[1]/"preprocess_scripts"/"generate_training_set.py"
FEATURES=("routability_features_decompressed/macro_region",
          "routability_features_decompressed/RUDY/RUDY",
          "routability_features_decompressed/RUDY/RUDY_pin")
LABELS=("routability_features_decompressed/congestion/congestion_global_routing/overflow_based/congestion_GR_horizontal_overflow",
        "routability_features_decompressed/congestion/congestion_global_routing/overflow_based/congestion_GR_vertical_overflow")

def fixture(root,filename,valid=True):
    matrix=np.array([[0.0,1.0],[2.0,4.0]],dtype=np.float32)
    for index,entry in enumerate(FEATURES+LABELS):
        path=root/entry
        path.mkdir(parents=True,exist_ok=True)
        if valid or index!=0:
            np.save(path/filename,matrix*(index+1))

def run(root,save):
    return subprocess.run([sys.executable,str(SCRIPT),"--task","congestion","--data_path",str(root),"--save_path",str(save)],
                          capture_output=True,text=True,timeout=60)

class TrainingWorkerExit(unittest.TestCase):
    def test_missing_feature_worker_failure_not_success(self):
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d)/"data";out=pathlib.Path(d)/"output"
            fixture(root,"sample.npy",False)
            result=run(root,out)
            self.assertNotEqual(result.returncode,0)
            self.assertIn("training-set worker",result.stderr)
            self.assertIn("partial outputs may exist",result.stderr)

    def test_success_creates_finite_feature_and_label_files(self):
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d)/"data";out=pathlib.Path(d)/"output"
            fixture(root,"sample.npy")
            result=run(root,out)
            self.assertEqual(result.returncode,0,result.stderr)
            x=np.load(out/"congestion/feature/sample.npy")
            y=np.load(out/"congestion/label/sample.npy")
            self.assertEqual(x.shape,(256,256,3));self.assertEqual(y.shape,(256,256,1))
            self.assertTrue(np.isfinite(x).all() and np.isfinite(y).all())

    def test_all_failed_workers_are_reported_after_join(self):
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d)/"data";out=pathlib.Path(d)/"output"
            # Force two chunks without expensive preprocessing: each worker
            # immediately encounters a missing first feature.
            labels=root/LABELS[0];labels.mkdir(parents=True)
            for i in range(1001):(labels/f"s{i}.npy").touch()
            result=run(root,out)
            self.assertNotEqual(result.returncode,0)
            self.assertIn("worker 0 (exit 1)",result.stderr)
            self.assertIn("worker 1 (exit 1)",result.stderr)
