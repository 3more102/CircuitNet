import unittest
from unittest.mock import patch

import numpy as np
import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location("augmentation",Path(__file__).resolve().parents[1]/"datasets"/"augmentation.py")
augmentation=importlib.util.module_from_spec(spec)
spec.loader.exec_module(augmentation)


class RotationListMembers(unittest.TestCase):
    def test_all_members_kept_and_rotated_contiguously(self):
        a=np.arange(6).reshape(2,3)
        b=np.arange(12).reshape(3,4)+100
        source=[a,b]
        result={"feature":source,"label":a+200}
        with patch.object(augmentation.np.random,"random",side_effect=[0.0,0.1]):
            out=augmentation.Rotation(rotate_ratio=1)(result)
        self.assertIsInstance(out["feature"],list)
        self.assertEqual(len(out["feature"]),2)
        np.testing.assert_array_equal(out["feature"][0],[[3,0],[4,1],[5,2]])
        np.testing.assert_array_equal(out["feature"][1],[[108,104,100],[109,105,101],[110,106,102],[111,107,103]])
        np.testing.assert_array_equal(out["label"],[[203,200],[204,201],[205,202]])
        self.assertTrue(all(x.flags.c_contiguous for x in out["feature"]))
        self.assertEqual(len(source),2)
        np.testing.assert_array_equal(a,np.arange(6).reshape(2,3))

    def test_mixed_empty_singleton_and_per_key_axes(self):
        tensor=np.arange(24).reshape(2,3,4)
        result={"feature":[tensor],"label":[],"aux":tensor}
        transform=augmentation.Rotation(keys=["feature","label","aux"],axis={"feature":(1,2),"label":(0,1),"aux":(0,1)},rotate_ratio=1)
        with patch.object(augmentation.np.random,"random",side_effect=[0.0,0.1]):
            out=transform(result)
        self.assertEqual(len(out["feature"]),1)
        np.testing.assert_array_equal(out["feature"][0],np.rot90(tensor,-1,axes=(1,2)))
        np.testing.assert_array_equal(out["aux"],np.rot90(tensor,-1,axes=(0,1)))
        self.assertEqual(out["label"],[])

    def test_skip_preserves_members_and_existing_flip_behavior(self):
        original=[np.arange(6,dtype=np.uint8).reshape(2,3),np.ones((2,3),dtype=np.uint8)]
        result={"feature":original,"label":np.arange(6,dtype=np.uint8).reshape(2,3)}
        with patch.object(augmentation.np.random,"random",return_value=0.9):
            out=augmentation.Rotation(rotate_ratio=0.1)(result)
        self.assertIs(out["feature"],original)
        with patch.object(augmentation.np.random,"random",return_value=0.0):
            out=augmentation.Flip(flip_ratio=1)(result)
        self.assertIs(out["feature"],original)
        np.testing.assert_array_equal(original[0],[[2,1,0],[5,4,3]])
