"""ctypes bindings to the C++ core (cpp/). The library is built by CMake into build/libmhi.so."""

from __future__ import annotations

import ctypes as C
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
N_FEATURES = 10
J = 21


class Params(C.Structure):
    _fields_ = [
        ("robust", C.c_int),
        ("skeleton", C.c_int),
        ("filter", C.c_int),
        ("inlier_px", C.c_double),
        ("min_conf", C.c_double),
        ("refine_iters", C.c_int),
        ("calib_frames", C.c_int),
        ("bone_tolerance", C.c_double),
        ("bone_reject", C.c_double),
        ("max_wrist_jump", C.c_double),
        ("max_rel_speed", C.c_double),
        ("max_fill_frames", C.c_int),
        ("fill_decay", C.c_double),
        ("min_cutoff", C.c_double),
        ("beta", C.c_double),
        ("d_cutoff", C.c_double),
        ("window", C.c_int),
    ]


class DetectParams(C.Structure):
    _fields_ = [("on", C.c_double), ("off", C.c_double), ("confirm", C.c_int), ("refractory", C.c_int)]


_D = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_U8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
_I = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")


def _load() -> C.CDLL:
    path = Path(os.environ.get("MHI_LIB", ROOT / "build" / "libmhi.so"))
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: build the core first (cmake -S . -B build && cmake --build build)")
    lib = C.CDLL(str(path))
    lib.mhi_default_params.argtypes = [C.POINTER(Params)]
    lib.mhi_project.argtypes = [_D, _D, _D, _D, _D]
    lib.mhi_project.restype = C.c_int
    lib.mhi_triangulate.argtypes = [C.c_int, _D, _D, _D, _D, _D, C.POINTER(Params), _D]
    lib.mhi_triangulate.restype = C.c_int
    lib.mhi_track_session.argtypes = [C.c_int, _D, _D, _D, C.POINTER(Params), C.c_int, _D, _D, _D, _D, _U8, _D]
    lib.mhi_track_session.restype = C.c_int
    lib.mhi_mlp_forward.argtypes = [C.c_int, C.c_int, C.c_int, _D, _D, _D, _D, _D, _D, _D, _D]
    lib.mhi_detect.argtypes = [C.c_int, C.c_int, _D, C.POINTER(DetectParams), C.c_int, _I]
    lib.mhi_detect.restype = C.c_int
    return lib


_lib: C.CDLL | None = None


def lib() -> C.CDLL:
    global _lib
    if _lib is None:
        _lib = _load()
    return _lib


def params(cfg: dict, **stages: int) -> Params:
    p = Params()
    lib().mhi_default_params(C.byref(p))
    for k, v in {**cfg, **stages}.items():
        setattr(p, k, v)
    return p


def _c(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def triangulate(intr, R, t, uv, conf, p: Params) -> tuple[int, np.ndarray]:
    X = np.zeros(3)
    n = lib().mhi_triangulate(len(intr), _c(intr), _c(R), _c(t), _c(uv), _c(conf), C.byref(p), X)
    return n, X


def track(intr, R, t, p: Params, ts, uv, conf) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the tracker over a session. Returns joints (T, 21, 3), valid (T, 21) and frame features (T, 8)."""
    T, ncam = uv.shape[0], uv.shape[1]
    joints = np.zeros(T * J * 3)
    valid = np.zeros(T * J, dtype=np.uint8)
    feats = np.zeros(T * N_FEATURES)
    rc = lib().mhi_track_session(ncam, _c(intr), _c(R), _c(t), C.byref(p), T, _c(ts), _c(uv), _c(conf), joints, valid, feats)
    if rc:
        raise RuntimeError(f"mhi_track_session failed ({rc})")
    return joints.reshape(T, J, 3), valid.reshape(T, J).astype(bool), feats.reshape(T, N_FEATURES)


def mlp_forward(x, mean, std, W1, b1, W2, b2) -> np.ndarray:
    out = np.zeros(W2.shape[0])
    lib().mhi_mlp_forward(len(x), W1.shape[0], W2.shape[0], _c(x), _c(mean), _c(std), _c(W1), _c(b1), _c(W2), _c(b2), out)
    return out


def detect(probs: np.ndarray, d: dict, max_events: int = 4096) -> list[tuple[int, int, int]]:
    dp = DetectParams(d["open"], d["close"], d["confirm"], d["refractory"])
    out = np.zeros(max_events * 3, dtype=np.int32)
    n = lib().mhi_detect(probs.shape[0], probs.shape[1], _c(probs), C.byref(dp), max_events, out)
    return [tuple(int(v) for v in out[i * 3 : i * 3 + 3]) for i in range(n)]
