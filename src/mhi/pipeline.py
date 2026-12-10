"""
From detections to gestures: the monocular baseline's 2D features, the feature window, the classifier (trained here
in numpy, run on device by the C++ core) and the hand-tuned rules the learned classifier is compared with.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mhi import core

N_CLASSES = 5


def best_camera(conf: np.ndarray) -> int:
    """The one camera a single-camera device would have: the one that saw this hand best over the session."""
    return int(np.argmax(conf.sum(axis=(0, 2))))


def mono_features(uv: np.ndarray, conf: np.ndarray, ts: np.ndarray, cam: int) -> np.ndarray:
    """2D analogues of the core's ten features, from one camera's keypoints. NaN where a needed joint is missing."""
    P = uv[:, cam].astype(float)
    P[conf[:, cam] <= 0] = np.nan
    T = P.shape[0]
    s = np.linalg.norm(P[:, 9] - P[:, 0], axis=-1)
    gap = np.linalg.norm(P[:, 4] - P[:, 8], axis=-1) / s
    tips = np.stack([np.linalg.norm(P[:, k] - P[:, 0], axis=-1) for k in (8, 12, 16, 20)], axis=-1) / s[:, None]
    index_ext = tips[:, 0] - tips[:, 1:].mean(axis=1)
    curl = tips.mean(axis=1)
    palm = P[:, [0, 5, 9, 13, 17]].mean(axis=1)
    axis = (P[:, 9] - P[:, 0]) / s[:, None]
    rel = P[:, 8] - palm
    dt = np.diff(ts, prepend=ts[0] - (ts[1] - ts[0]))

    def d(x):
        out = np.zeros_like(x)
        out[1:] = (x[1:] - x[:-1]) / dt[1:, None] if x.ndim == 2 else (x[1:] - x[:-1]) / dt[1:]
        return out

    f = np.full((T, core.N_FEATURES), np.nan)
    f[:, 0] = gap
    f[:, 1] = d(gap)
    f[:, 2] = index_ext
    f[:, 3] = np.einsum("tj,tj->t", d(rel), axis) / s
    f[:, 4] = curl
    f[:, 5] = d(curl)
    vpalm = d(palm)
    f[:, 6] = vpalm[:, 0] / s
    f[:, 7] = np.linalg.norm(vpalm, axis=-1) / s
    seen = conf[:, cam] > 0
    f[:, 8] = seen[:, [3, 4, 7, 8]].mean(axis=1)
    f[:, 9] = seen.mean(axis=1)
    return f


def windowed(f: np.ndarray, w: int) -> np.ndarray:
    """(T, F) frame features -> (T, w * (F + 1)): the last w frames, NaN as 0 plus a 'seen' flag per frame."""
    T, F = f.shape
    seen = (~np.isnan(f).any(axis=1)).astype(float)
    g = np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
    g = np.clip(g, -50, 50)
    blocks = []
    for k in range(w):
        gk = np.zeros((T, F + 1))
        gk[k:, :F] = g[: T - k]
        gk[k:, F] = seen[: T - k]
        blocks.append(gk)
    return np.concatenate(blocks, axis=1)


@dataclass
class MLP:
    mean: np.ndarray
    std: np.ndarray
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray

    def probs(self, X: np.ndarray) -> np.ndarray:
        z = (X - self.mean) / self.std
        h = np.maximum(z @ self.W1.T + self.b1, 0)
        a = h @ self.W2.T + self.b2
        a -= a.max(axis=1, keepdims=True)
        e = np.exp(a)
        return e / e.sum(axis=1, keepdims=True)

    def to_json(self) -> dict:
        return {k: getattr(self, k).round(10).tolist() for k in ("mean", "std", "W1", "b1", "W2", "b2")}


def train_mlp(X: np.ndarray, y: np.ndarray, cfg: dict) -> MLP:
    """One hidden layer, weighted cross-entropy, Adam. Deterministic for a given seed."""
    r = np.random.default_rng(cfg["seed"])
    n, d = X.shape
    mean, std = X.mean(axis=0), X.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Z = (X - mean) / std
    h = cfg["hidden"]
    W1 = r.normal(0, np.sqrt(2 / d), (h, d))
    b1 = np.zeros(h)
    W2 = r.normal(0, np.sqrt(1 / h), (N_CLASSES, h))
    b2 = np.zeros(N_CLASSES)
    counts = np.bincount(y, minlength=N_CLASSES).astype(float)
    cw = (counts.sum() / np.maximum(counts, 1)) ** cfg["class_weight_power"]
    cw /= cw[y].mean()
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step, lr, wd = 0, cfg["lr"], cfg["weight_decay"]
    for _ in range(cfg["epochs"]):
        order = r.permutation(n)
        for s in range(0, n, cfg["batch"]):
            idx = order[s : s + cfg["batch"]]
            zb, yb, wb = Z[idx], y[idx], cw[y[idx]]
            hpre = zb @ W1.T + b1
            hb = np.maximum(hpre, 0)
            a = hb @ W2.T + b2
            a -= a.max(axis=1, keepdims=True)
            p = np.exp(a)
            p /= p.sum(axis=1, keepdims=True)
            g = p.copy()
            g[np.arange(len(idx)), yb] -= 1
            g *= (wb / len(idx))[:, None]
            gW2 = g.T @ hb + wd * W2
            gb2 = g.sum(axis=0)
            gh = (g @ W2) * (hpre > 0)
            gW1 = gh.T @ zb + wd * W1
            gb1 = gh.sum(axis=0)
            step += 1
            for i, gr in enumerate([gW1, gb1, gW2, gb2]):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                params[i] -= lr * (m[i] / (1 - 0.9**step)) / (np.sqrt(v[i] / (1 - 0.999**step)) + 1e-8)
    return MLP(mean, std, *params)


def rule_probs(f: np.ndarray, rules: dict) -> np.ndarray:
    """Hand-tuned thresholds on the current frame's 3D features, as one-hot probabilities."""
    T = f.shape[0]
    g = np.nan_to_num(f, nan=np.inf)
    out = np.zeros((T, N_CLASSES))
    cls = np.zeros(T, dtype=int)
    cls[np.nan_to_num(f[:, 7], nan=0) > rules["swipe_speed"]] = 4
    cls[(g[:, 4] < rules["grab_curl"]) & (cls == 0)] = 3
    tap = (np.nan_to_num(f[:, 3], nan=0) < rules["tap_velocity"]) & (np.nan_to_num(f[:, 2], nan=0) > rules["tap_index_ext"])
    cls[tap & (cls == 0)] = 2
    cls[(g[:, 0] < rules["pinch_gap"]) & (cls == 0)] = 1
    out[np.arange(T), cls] = 1.0
    return out
