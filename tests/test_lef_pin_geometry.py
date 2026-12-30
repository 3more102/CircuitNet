"""Obstruction geometry must not leak into the next macro's pin features."""
import sys
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"feature_extraction"))
from src.read import read_lef


class LefPinGeometryTest(unittest.TestCase):
    def test_obstructions_and_non_macro_rects_are_not_pin_rects(self):
        source="""VERSION 5.8 ;
MACRO A
 SIZE 10 BY 20 ;
 PIN A1
  PORT
   LAYER M1 ;
   RECT 1 2 3 4 ;
   RECT 2 1 5 3 ;
  END
 END A1
 OBS
  LAYER M1 ;
  RECT 0 0 10 20 ;
 END
END A
VIA VX DEFAULT
 LAYER M1 ;
 RECT -1 -1 1 1 ;
END VX
MACRO B
 SIZE 8 BY 9 ;
 PIN B1
  PORT
   LAYER M1 ;
   RECT 3 4 5 6 ;
  END
 END B1
 PIN B2
  PORT
   LAYER M2 ;
   RECT 5 6 7 8 ;
  END
 END B2
 OBS
  LAYER M2 ;
  RECT 0 0 8 9 ;
 END
END B
END LIBRARY
"""
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"cells.lef";p.write_text(source)
            result=read_lef(p,{},1000)
            self.assertEqual(result,{
                "A":{"size":[10000,20000],"pin":{"A1":[1000,1000,5000,4000]}},
                "B":{"size":[8000,9000],"pin":{"B1":[3000,4000,5000,6000],
                                                 "B2":[5000,6000,7000,8000]}}
            })

if __name__=="__main__":
    unittest.main()
