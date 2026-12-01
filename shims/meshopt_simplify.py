"""meshoptimizer (MIT, github.com/zeux/meshoptimizer, pinned and built by setup.sh / setup.ps1) as the final
simplifier of the export at low face budgets.

    import meshopt_simplify
    meshopt_simplify.available()                      # the shared library was built
    v, f = meshopt_simplify.simplify(v, f, target)    # torch tensors in and out (same device)

The mesh is welded by exact position, simplified with meshopt_simplify (no error cap, the face count decides;
edge collapses that keep the topology and do not flip triangles), and its unused vertices dropped. CPU only:
a few seconds at 200k-500k faces. TRELLIS_MESHOPT_LIB overrides the library path.
"""
import ctypes
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# the pinned release (setup.sh / setup.ps1 SOURCES)
VERSION = "1.3"
COMMIT = "9e1f07b159d3cb777f1c67ed31fc11fd117986f4"
_NAME = {"win32": "meshoptimizer.dll", "darwin": "libmeshoptimizer.dylib"}.get(sys.platform, "libmeshoptimizer.so")
_lib = None


def library_path():
    return Path(os.environ.get("TRELLIS_MESHOPT_LIB") or ROOT / "third_party" / "meshoptimizer" / "build" / _NAME)


def _load():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(str(library_path()))
        u32p, f32p, vp, sz = ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_size_t
        lib.meshopt_generateVertexRemap.argtypes = [u32p, u32p, sz, vp, sz, sz]
        lib.meshopt_generateVertexRemap.restype = sz
        lib.meshopt_remapVertexBuffer.argtypes = [vp, vp, sz, sz, u32p]
        lib.meshopt_remapVertexBuffer.restype = None
        lib.meshopt_remapIndexBuffer.argtypes = [u32p, u32p, sz, u32p]
        lib.meshopt_remapIndexBuffer.restype = None
        lib.meshopt_simplify.argtypes = [u32p, u32p, sz, f32p, sz, sz, sz, ctypes.c_float, ctypes.c_uint, f32p]
        lib.meshopt_simplify.restype = sz
        lib.meshopt_optimizeVertexFetchRemap.argtypes = [u32p, u32p, sz, sz]
        lib.meshopt_optimizeVertexFetchRemap.restype = sz
        _lib = lib
    return _lib


def available():
    try:
        _load()
        return True
    except OSError:
        return False


def _p(a, t):
    return a.ctypes.data_as(ctypes.POINTER(t))


def simplify_arrays(vertices, faces, target_faces):
    """float32 (N, 3), (M, 3) indices -> float32 (N', 3), uint32 (M', 3) with at most target_faces faces."""
    lib = _load()
    u32, f32 = ctypes.c_uint, ctypes.c_float
    v = np.ascontiguousarray(vertices, dtype=np.float32)
    f = np.ascontiguousarray(faces, dtype=np.uint32).reshape(-1)
    nv, ni = len(v), len(f)
    # weld vertices with the same position (the simplifier only collapses along shared vertices)
    remap = np.empty(nv, np.uint32)
    uv = lib.meshopt_generateVertexRemap(_p(remap, u32), _p(f, u32), ni, v.ctypes.data, nv, 12)
    wv = np.empty((uv, 3), np.float32)
    wf = np.empty(ni, np.uint32)
    lib.meshopt_remapVertexBuffer(wv.ctypes.data, v.ctypes.data, nv, 12, _p(remap, u32))
    lib.meshopt_remapIndexBuffer(_p(wf, u32), _p(f, u32), ni, _p(remap, u32))
    out = np.empty(ni, np.uint32)
    err = f32(0)
    n = lib.meshopt_simplify(_p(out, u32), _p(wf, u32), ni, _p(wv, f32), uv, 12, int(target_faces) * 3,
                             1.0, 0, ctypes.byref(err))
    out = out[:n].copy()
    # drop the vertices no face uses any more
    fr = np.empty(uv, np.uint32)
    cv = lib.meshopt_optimizeVertexFetchRemap(_p(fr, u32), _p(out, u32), n, uv)
    ov = np.empty((cv, 3), np.float32)
    of = np.empty(n, np.uint32)
    lib.meshopt_remapVertexBuffer(ov.ctypes.data, wv.ctypes.data, uv, 12, _p(fr, u32))
    lib.meshopt_remapIndexBuffer(_p(of, u32), _p(out, u32), n, _p(fr, u32))
    return ov, of.reshape(-1, 3)


def simplify(vertices, faces, target_faces):
    """torch (N, 3) float, (M, 3) int -> torch float32, int32 on the input's device."""
    import torch
    ov, of = simplify_arrays(vertices.detach().float().cpu().numpy(), faces.detach().int().cpu().numpy(), target_faces)
    dev = vertices.device
    return (torch.from_numpy(ov).to(dev).contiguous(),
            torch.from_numpy(of.astype(np.int32)).to(dev).contiguous())
