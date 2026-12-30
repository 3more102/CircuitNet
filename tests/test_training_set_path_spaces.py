"""Training set output paths containing spaces require no manual shell quoting."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/"routability_ir_drop_prediction/preprocess_scripts/generate_training_set.py"
FEATURES=["routability_features_decompressed/macro_region",
          "routability_features_decompressed/RUDY/RUDY",
          "routability_features_decompressed/RUDY/RUDY_pin"]
LABELS=["routability_features_decompressed/congestion/congestion_global_routing/overflow_based/congestion_GR_horizontal_overflow",
        "routability_features_decompressed/congestion/congestion_global_routing/overflow_based/congestion_GR_vertical_overflow"]


class TrainingSetPathSpacesTest(unittest.TestCase):
    def test_actual_cli_preserves_arrays_in_space_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            data=p/"source data"
            for i,sub in enumerate(FEATURES+LABELS):
                directory=data/sub
                directory.mkdir(parents=True)
                np.save(directory/"pattern.npy",np.array([[0,1,2],[3,5,8]],dtype=np.float64)+i)
            outputs=[]
            for output in (p/"control",p/"output with spaces"):
                run=subprocess.run([sys.executable,str(SCRIPT),"--task","congestion",
                                    "--data_path",str(data),"--save_path",str(output)],
                                   cwd=p,capture_output=True,text=True,timeout=30)
                self.assertEqual(run.returncode,0,run.stderr)
                paths=[output/"congestion"/kind/"pattern.npy" for kind in ("feature","label")]
                self.assertTrue(all(path.is_file() for path in paths),run.stdout+run.stderr)
                outputs.append([np.load(path) for path in paths])
            for actual,expected in zip(outputs[1],outputs[0]):
                np.testing.assert_array_equal(actual,expected)
            self.assertEqual(outputs[1][0].shape,(256,256,3))
            self.assertEqual(outputs[1][1].shape,(256,256,1))

if __name__=="__main__":
    unittest.main()
