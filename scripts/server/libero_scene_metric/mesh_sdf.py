"""CPU exact convex-hull distance for cached physical SDF generation."""
import ctypes
import functools
from pathlib import Path
import subprocess
import numpy as np
from scipy.spatial import ConvexHull
from common import OUT,write_json


@functools.lru_cache(maxsize=1)
def native():
    library=OUT/'mesh_sdf.so';command=['c++','-std=c++17','-O3','-shared','-fPIC',str(Path(__file__).with_suffix('.cpp')),'-o',str(library)]
    if library.exists():raise FileExistsError(library)
    result=subprocess.run(command,capture_output=True,text=True)
    write_json(OUT/'mesh_sdf_build.json',dict(command=command,returncode=result.returncode,stderr=result.stderr));result.check_returncode()
    lib=ctypes.CDLL(str(library));function=lib.convex_sdf
    f64=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    function.argtypes=[f64,ctypes.c_long,f64,ctypes.c_int,f64,ctypes.c_int,f64];function.restype=None
    return function


def distance(points,vertices):
    hull=ConvexHull(vertices);tri=np.ascontiguousarray(vertices[hull.simplices],dtype=np.float64)
    planes=np.ascontiguousarray(np.unique(np.round(hull.equations,12),axis=0))
    points=np.ascontiguousarray(points,dtype=np.float64);out=np.empty(len(points))
    native()(points,len(points),tri,len(tri),planes,len(planes),out)
    return out
