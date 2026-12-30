import concurrent.futures
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from feature_extraction.src import util


class ParallelFeatureSaves(unittest.TestCase):
    def test_competing_writers_create_directory_and_keep_all_arrays(self):
        for name, suffix in (("save",".npy"),("save_npz",".npz")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                dest=Path(tmp)/"nested"/"features"
                original=os.makedirs
                barrier=threading.Barrier(4)
                def mkdir(path,*args,**kwargs):
                    if Path(path)==dest:
                        barrier.wait(timeout=10)
                    return original(path,*args,**kwargs)
                def worker(i):
                    getattr(util,name)(tmp,"nested/features",f"worker{i}",np.arange(6).reshape(2,3)+i)
                with patch.object(util.os,"makedirs",side_effect=mkdir):
                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                        list(pool.map(worker,range(4)))
                for i in range(4):
                    value=np.load(dest/(f"worker{i}"+suffix))
                    if name=="save_npz":
                        with value:
                            np.testing.assert_array_equal(value["arr_0"],np.arange(6).reshape(2,3)+i)
                    else:
                        np.testing.assert_array_equal(value,np.arange(6).reshape(2,3)+i)
    def test_existing_directory_sequential_and_file_collision(self):
        for method,suffix in ((util.save,".npy"),(util.save_npz,".npz")):
            with self.subTest(method=method.__name__), tempfile.TemporaryDirectory() as tmp:
                Path(tmp,"existing").mkdir()
                method(tmp,"existing","sample",np.array([1,2]))
                method(tmp,"existing","sample2",np.array([3,4]))
                self.assertTrue(Path(tmp,"existing","sample"+suffix).is_file())
                self.assertTrue(Path(tmp,"existing","sample2"+suffix).is_file())
                Path(tmp,"occupied").write_text("not a directory")
                with self.assertRaises(OSError):
                    method(tmp,"occupied","sample",np.ones(1))
