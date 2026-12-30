import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from process_data import Paraser
from src.read import read_lef

LEF_TEXT="""MACRO SYNTHETIC
  SIZE 1 BY 2 ;
  PIN A
    LAYER M1 ;
    RECT 0 0 1 1 ;
  END A
END SYNTHETIC
"""

class FeatureCLIOptions(unittest.TestCase):
    def test_defaults_and_explicit_typed_options(self):
        p=Paraser().parser
        default=p.parse_args([])
        self.assertEqual(default.lef_path,["./LEF/circuitnet.lef"])
        self.assertEqual(default.unit,2000)
        self.assertEqual(default.process_capacity,10)
        self.assertFalse(default.debug)
        explicit=p.parse_args(["--lef_path","a.lef","b.lef","--unit","1000","--process_capacity","2","--debug"])
        self.assertEqual(explicit.lef_path,["a.lef","b.lef"])
        self.assertEqual(explicit.unit,1000)
        self.assertEqual(explicit.process_capacity,2)
        self.assertTrue(explicit.debug)

    def test_legacy_debug_values_and_invalid_positive_numbers(self):
        p=Paraser().parser
        for raw,expected in (("True",True),("false",False),("1",True),("0",False)):
            with self.subTest(raw=raw):
                self.assertIs(p.parse_args(["--debug",raw]).debug,expected)
        for opt,val in (("--unit","0"),("--unit","-1"),("--unit","bad"),("--process_capacity","0"),("--process_capacity","-3"),("--process_capacity","2.5"),("--debug","bogus")):
            with self.subTest(opt=opt,val=val):
                with self.assertRaises(SystemExit) as caught:
                    p.parse_args([opt,val])
                self.assertEqual(caught.exception.code,2)

    def test_real_cli_with_synthetic_lef_and_empty_workspace(self):
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d);data=root/"data";data.mkdir()
            lefs=[root/"a.lef",root/"b.lef"]
            for p in lefs:p.write_text(LEF_TEXT)
            for i,debug in enumerate((["--debug"],["--debug","true"],["--debug","False"],[])):
                with self.subTest(debug=debug):
                    saved=root/f"result{i}"
                    args=[sys.executable,str(ROOT/"process_data.py"),"--data_root",str(data),"--save_path",str(saved),"--lef_path",*[str(p) for p in lefs],
                          "--unit","1000","--process_capacity","2",*debug]
                    result=subprocess.run(args,capture_output=True,text=True,cwd=root,timeout=30)
                    self.assertEqual(result.returncode,0,result.stderr)
                    self.assertTrue(saved.is_dir())
                    self.assertEqual(list(saved.iterdir()),[])
            opts=Paraser().parser.parse_args(["--unit","1000"])
            metadata=read_lef(lefs[0],{},opts.unit)
            self.assertEqual(metadata["SYNTHETIC"]["size"],[1000.,2000.])

    def test_default_cli_compatible_empty_workspace(self):
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d)
            (root/"LEF").mkdir();(root/"data").mkdir()
            (root/"LEF/circuitnet.lef").write_text(LEF_TEXT)
            result=subprocess.run([sys.executable,str(ROOT/"process_data.py")],
                                  capture_output=True,text=True,cwd=root,timeout=30)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertTrue((root/"out").is_dir())
