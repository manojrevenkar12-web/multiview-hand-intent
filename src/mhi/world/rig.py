"""
The headset's cameras and the 2D keypoint detector each one runs.

The tracker is given the factory calibration; the true extrinsics drift a little over a session. The detector is
simulated with the failure modes that matter on real headsets: pixel noise that grows in poor light, fingers hidden
behind the hand, dropouts that last a few frames, confident detections in the wrong place, and fingertips confused
with their neighbours. Decisions hold for a block of frames, as they do on real video, rather than flickering.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mhi.lib.keyed import normal, tag, uniform
from mhi.world.hand import Session


@dataclass
class Rig:
    names: list
    intr: np.ndarray  # (C, 4) fx, fy, cx, cy
    R: np.ndarray  # (C, 3, 3) head -> camera
    t: np.ndarray  # (C, 3)
    width: int
    height: int


def look_rotation(look: np.ndarray) -> np.ndarray:
    """Head->camera rotation for a camera looking along `look` (head frame: x right, y down, z forward)."""
    z = look / np.linalg.norm(look)
    y = np.array([0.0, 1.0, 0.0]) - z[1] * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z])


def make_rig(world: dict) -> Rig:
    rc = world["rig"]
    names, intr, R, t = [], [], [], []
    for c in rc["cameras"]:
        Rc = look_rotation(np.array(c["look"], dtype=float))
        names.append(c["name"])
        intr.append([c["f"], c["f"], rc["width"] / 2, rc["height"] / 2])
        R.append(Rc)
        t.append(-Rc @ np.array(c["pos"], dtype=float))
    return Rig(names, np.array(intr, float), np.array(R), np.array(t), rc["width"], rc["height"])


def axis_angle(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """(T, 3, 3) rotations about one fixed axis by angles (T,)."""
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3)[None] + s * K[None] + (1 - c) * (K @ K)[None]


def project(rig_R: np.ndarray, rig_t: np.ndarray, intr: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """X (T, J, 3), R (T, C, 3, 3) or (C, 3, 3) -> uv (T, C, J, 2), depth (T, C, J)."""
    if rig_R.ndim == 3:
        rig_R = np.broadcast_to(rig_R, (X.shape[0],) + rig_R.shape)
    Xc = np.einsum("tcij,tkj->tcki", rig_R, X) + rig_t[None, :, None, :]
    z = Xc[..., 2]
    zs = np.where(z > 1e-6, z, 1e-6)
    u = intr[None, :, None, 0] * Xc[..., 0] / zs + intr[None, :, None, 2]
    v = intr[None, :, None, 1] * Xc[..., 1] / zs + intr[None, :, None, 3]
    return np.stack([u, v], axis=-1), z


def detect(world: dict, rig: Rig, sess: Session, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D detections (T, C, 21, 2), confidences (T, C, 21) and the true visibility mask (T, C, 21)."""
    d = world["detector"]
    light = d["lighting"][sess.lighting]
    T, C, J = len(sess.ts), len(rig.names), 21
    key = tag("detector", world["seeds"][split], sess.sid)
    f = np.arange(T)[:, None, None]
    c = np.arange(C)[None, :, None]
    j = np.arange(J)[None, None, :]
    block = (f // max(1, int(round(d["block_s"] * world["fps"])))).astype(np.int64)

    # True extrinsics: a slow drift away from the factory calibration.
    drift = np.radians(world["rig"]["drift_deg"]) * sess.ts / sess.ts[-1]
    R_true = np.empty((T, C, 3, 3))
    for ci in range(C):
        ax = normal(tag("drift-axis", key, ci), np.arange(3))
        R_true[:, ci] = axis_angle(ax, drift) @ rig.R[ci]
    t_true = rig.t
    uv, depth = project(R_true, t_true, rig.intr, sess.joints)

    m = world["rig"]["margin_px"]
    in_view = (depth > 0.02) & (uv[..., 0] > m) & (uv[..., 0] < rig.width - m) & (uv[..., 1] > m) & (uv[..., 1] < rig.height - m)

    # Self-occlusion: from the back of the hand, curled fingers and an opposed thumb are hidden.
    X = sess.joints
    wrist, idx_mcp, pinky_mcp = X[:, 0], X[:, 5], X[:, 17]
    back = np.cross(pinky_mcp - wrist, idx_mcp - wrist)  # out of the back of a right hand
    back /= np.linalg.norm(back, axis=-1, keepdims=True)
    centres = -np.einsum("cij,ci->cj", rig.R, rig.t)  # camera centres in the head frame
    palm = (X[:, 0] + X[:, 5] + X[:, 9] + X[:, 13] + X[:, 17]) / 5
    to_cam = centres[None] - palm[:, None]
    sees_back = np.einsum("tcj,tj->tc", to_cam, back) > 0
    tip_curl = np.stack([np.linalg.norm(X[:, k] - X[:, 0], axis=-1) for k in (8, 12, 16, 20)], axis=-1)
    scale = np.linalg.norm(X[:, 9] - X[:, 0], axis=-1)
    curled = np.clip(1.6 - tip_curl / scale[:, None], 0, 1)  # (T, 4): 0 open .. 1 fist
    finger_of = np.array([0] + [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4 + [5] * 4)
    seg = np.array([0] + [1, 2, 3, 4] * 5)
    p_hide = np.zeros((T, C, J))
    for fi in range(2, 6):
        cols = (finger_of == fi) & (seg >= 2)
        p_hide[:, :, cols] = (d["self_occlusion"] * curled[:, fi - 2])[:, None, None] * sees_back[:, :, None]
    thumb_close = np.clip(1 - np.linalg.norm(X[:, 4] - X[:, 8], axis=-1) / (0.5 * scale), 0, 1)
    p_hide[:, :, [3, 4]] = (d["thumb_behind_index"] * thumb_close)[:, None, None] * sees_back[:, :, None]
    hidden = uniform(tag("occlude", key), block, c, j) < p_hide
    dropped = uniform(tag("drop", key), block, c, j) < light["drop"]
    visible = in_view & ~hidden & ~dropped

    sigma = d["noise_px"] * light["noise"]
    noise = np.stack([normal(tag("nu", key), f, c, j), normal(tag("nv", key), f, c, j)], axis=-1) * sigma
    obs = uv + noise
    out = uniform(tag("outlier", key), f, c, j) < d["outlier"]
    ang = 2 * np.pi * uniform(tag("out-angle", key), f, c, j)
    mag = d["outlier_px"][0] + (d["outlier_px"][1] - d["outlier_px"][0]) * uniform(tag("out-mag", key), f, c, j)
    obs = obs + out[..., None] * np.stack([np.cos(ang), np.sin(ang)], axis=-1) * mag[..., None]
    swap = uniform(tag("swap", key), block[:, :, 0], c[:, :, 0]) < d["swap"]
    a, b = obs[:, :, 8].copy(), obs[:, :, 12].copy()
    obs[:, :, 8] = np.where(swap[..., None], b, a)
    obs[:, :, 12] = np.where(swap[..., None], a, b)

    conf = np.where(visible, np.clip(0.95 - 0.05 * light["noise"] + 0.05 * normal(tag("conf", key), f, c, j), 0.3, 1.0), 0.0)
    obs = np.where(visible[..., None], obs, 0.0)
    return obs, conf, in_view & ~hidden
