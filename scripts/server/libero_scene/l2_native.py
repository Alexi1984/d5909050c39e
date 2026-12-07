"""Build and load a CPU-only candidate loop against the installed MuJoCo ABI."""
import ctypes
import functools
import os
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from common import OUT, write_json


def build_native():
    source = Path(__file__).with_suffix(".c")
    library = OUT / "l2_native.so"
    assert not library.exists(), library
    package = Path(mujoco.__file__).resolve().parent
    libraries = list(package.glob("libmujoco.so.*"))
    assert len(libraries) == 1, libraries
    command = ["cc", "-std=c11", "-shared", "-fPIC", "-O3", "-o", str(library), str(source),
               "-I" + str(package / "include"), str(libraries[0]), "-Wl,-rpath," + str(package)]
    process = subprocess.run(command, capture_output=True, text=True)
    write_json(OUT / "native_build.json", {"command": command, "returncode": process.returncode,
        "stdout": process.stdout, "stderr": process.stderr, "mujoco": mujoco.__version__})
    process.check_returncode()
    os.environ["AG_L2_NATIVE_LIBRARY"] = str(library)


@functools.lru_cache(maxsize=1)
def native_loop():
    path = os.environ.get("AG_L2_NATIVE_LIBRARY")
    if not path:
        return None
    library = ctypes.CDLL(path)
    function = library.l2_minimum_poses
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, f64, f64, i32, i32,
                         ctypes.c_int, ctypes.c_int, i64, ctypes.c_uint64, f64, i32, ctypes.c_int, f64]
    function.restype = ctypes.c_uint64
    return function
