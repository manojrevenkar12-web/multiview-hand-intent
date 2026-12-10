"""
The simulated hand: a 21-joint kinematic model driven by a script of gestures and near-misses.

Fingers bend in their own plane (three flexion angles from one curl value); the thumb is solved with FABRIK so its
tip reaches a target near the index fingertip without stretching a bone. Every person has a hand size, a speed and a
habitual palm roll, and every session has its own script. All randomness is keyed (lib/keyed.py), so every design
meets exactly the same hands.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mhi.lib.keyed import rng

CLASSES = ["none", "pinch", "tap", "grab", "swipe"]
CLS = {c: i for i, c in enumerate(CLASSES)}

# Model hand (scale 1), hand frame: x towards the thumb, y along the fingers, z out of the back of the hand.
MCP = {"index": (0.025, 0.090), "middle": (0.005, 0.095), "ring": (-0.013, 0.090), "pinky": (-0.030, 0.080)}
PHALANX = {"index": (0.040, 0.025, 0.022), "middle": (0.045, 0.028, 0.024), "ring": (0.042, 0.026, 0.023), "pinky": (0.033, 0.020, 0.020)}
SPREAD = {"index": 0.08, "middle": 0.0, "ring": -0.07, "pinky": -0.16}
FLEX_DEG = (80.0, 100.0, 70.0)  # MCP, PIP, DIP angles at full curl
THUMB_ROOT = (0.030, 0.035, -0.015)
THUMB_LEN = (0.044, 0.035, 0.030)
THUMB_OPEN = (0.72, 0.66, -0.22)
FINGERS = ["index", "middle", "ring", "pinky"]
FIRST_JOINT = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def envelope(t: np.ndarray, a: float, b: float, ramp: float) -> np.ndarray:
    """0 before a, ramps to 1, holds, ramps back to 0 by b."""
    return np.minimum(smoothstep((t - a) / ramp), smoothstep((b - t) / ramp))


def smooth_noise(t: np.ndarray, r: np.random.Generator, every: float, amp: float) -> np.ndarray:
    """A slow random curve: values at knots every `every` seconds, cosine-interpolated."""
    knots = r.uniform(-amp, amp, size=int(t[-1] / every) + 3)
    x = t / every
    i = np.floor(x).astype(int)
    w = (1 - np.cos(np.pi * (x - i))) / 2
    return knots[i] * (1 - w) + knots[i + 1] * w


def rot(axis: str, a: np.ndarray) -> np.ndarray:
    """Rotation matrices (T, 3, 3) about a head-frame axis."""
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    if axis == "x":
        m = [[o, z, z], [z, c, -s], [z, s, c]]
    elif axis == "y":
        m = [[c, z, s], [z, o, z], [-s, z, c]]
    else:
        m = [[c, -s, z], [s, c, z], [z, z, o]]
    return np.moveaxis(np.array(m), [0, 1], [-2, -1])


def finger_chain(curl: np.ndarray, name: str, s: np.ndarray) -> np.ndarray:
    """(T, 4, 3) joints of one finger in the hand frame: MCP, PIP, DIP, tip."""
    T = curl.shape[0]
    out = np.zeros((T, 4, 3))
    out[:, 0, 0], out[:, 0, 1] = MCP[name][0] * s, MCP[name][1] * s
    theta = np.zeros(T)
    spread = SPREAD[name] * (1 - curl)
    for k in range(3):
        theta = theta + np.radians(FLEX_DEG[k]) * curl
        d = np.stack([np.sin(spread) * np.cos(theta), np.cos(spread) * np.cos(theta), -np.sin(theta)], axis=-1)
        out[:, k + 1] = out[:, k] + PHALANX[name][k] * s[:, None] * d
    return out


def fabrik(root: np.ndarray, lengths: np.ndarray, target: np.ndarray, init: np.ndarray, iters: int = 12) -> np.ndarray:
    """Vectorised FABRIK: (T, 4, 3) chain from root towards target, every bone keeps its length."""
    P = init.copy()
    for _ in range(iters):
        P[:, 3] = target
        for i in (2, 1, 0):
            d = P[:, i] - P[:, i + 1]
            P[:, i] = P[:, i + 1] + lengths[:, i, None] * d / np.linalg.norm(d, axis=-1, keepdims=True)
        P[:, 0] = root
        for i in (0, 1, 2):
            d = P[:, i + 1] - P[:, i]
            P[:, i + 1] = P[:, i] + lengths[:, i, None] * d / np.linalg.norm(d, axis=-1, keepdims=True)
    return P


@dataclass
class Person:
    uid: str
    scale: float
    speed: float
    wrist: np.ndarray
    roll: float
    idle_curl: float


@dataclass
class Session:
    person: Person
    sid: str
    lighting: str
    ts: np.ndarray
    joints: np.ndarray  # (T, 21, 3) head frame
    labels: np.ndarray  # (T,) class per frame
    events: list = field(default_factory=list)  # (cls, start, end, ref) truth gestures
    negatives: list = field(default_factory=list)  # (kind, start, end)


def make_person(world: dict, split: str, i: int) -> Person:
    h = world["hand"]
    r = rng("person", world["seeds"][split], split, i)
    wb = h["wrist_base"]
    return Person(
        uid=f"{split}-{i:02d}",
        scale=float(r.uniform(*h["scale"])),
        speed=float(r.uniform(*h["speed"])),
        wrist=np.array([r.uniform(*wb["x"]), r.uniform(*wb["y"]), r.uniform(*wb["z"])]),
        roll=float(np.radians(r.uniform(*h["roll_deg"]))),
        idle_curl=float(r.uniform(*h["idle_curl"])),
    )


def _script(world: dict, person: Person, r: np.random.Generator, duration: float) -> list[tuple[str, float, float, dict]]:
    """Gestures and near-misses laid out in time, never overlapping."""
    a, n = world["activities"], world["negatives"]
    kinds = list(a["mix"]) + list(n["mix"])
    weights = np.array([a["mix"][k] * a["per_minute"] for k in a["mix"]] + [n["mix"][k] * n["per_minute"] for k in n["mix"]])
    rate = weights.sum() / 60.0
    out, t = [], 1.5
    while True:
        t += r.exponential(1 / rate) + 0.35
        kind = kinds[r.choice(len(kinds), p=weights / weights.sum())]
        if kind in a["duration"]:
            hold = r.uniform(*a["duration"][kind]) / person.speed
        elif kind == "reposition":
            hold = r.uniform(*n["reposition_s"]) / person.speed
        else:
            hold = r.uniform(0.4, 0.9) / person.speed
        ramp = (0.10 if kind in ("pinch", "near_pinch") else 0.14) / person.speed
        start, end = t, t + hold + 2 * ramp
        if end > duration - 1.0:
            break
        out.append((kind, start, end, {"ramp": ramp, "u": r.uniform(), "v": r.uniform(), "sign": r.choice([-1.0, 1.0])}))
        t = end
    return out


def make_session(world: dict, person: Person, split: str, k: int) -> Session:
    fps, duration = world["fps"], world["session_seconds"]
    a, n, h = world["activities"], world["negatives"], world["hand"]
    r = rng("session", world["seeds"][split], person.uid, k)
    T = int(fps * duration)
    t = np.arange(T) / fps
    s = np.full(T, person.scale)

    lights = list(world["detector"]["lighting"])
    lighting = lights[r.choice(len(lights), p=[world["detector"]["lighting"][x]["p"] for x in lights])]

    curl = {f: person.idle_curl + np.abs(smooth_noise(t, r, 0.8, 0.08)) for f in FINGERS}
    thumb_s = np.zeros(T)  # how far the thumb travels towards its target
    thumb_gap = np.full(T, 0.03)  # distance it stops short of the index tip
    wrist_off = np.stack([smooth_noise(t, r, 1.5, h["drift_m"]) for _ in range(3)], axis=-1)
    labels = np.zeros(T, dtype=np.int64)
    events, negatives = [], []

    for kind, start, end, q in _script(world, person, r, duration):
        ramp = q["ramp"]
        env = envelope(t, start, end, ramp)
        if kind in ("pinch", "near_pinch"):
            thumb_s = np.maximum(thumb_s, env)
            if kind == "pinch":
                thumb_gap = np.where(env > 0, a["contact_gap"], thumb_gap)
            else:
                g = n["near_pinch_gap"][0] + q["u"] * (n["near_pinch_gap"][1] - n["near_pinch_gap"][0])
                thumb_gap = np.where(env > 0, g, thumb_gap)
            curl["index"] = curl["index"] + env * (a["pinch_index_curl"] - curl["index"])
        elif kind == "tap":
            point = envelope(t, start - 0.15, end + 0.1, 0.12)
            for f in ("middle", "ring", "pinky"):
                curl[f] = curl[f] + point * (a["tap_point_curl"] - curl[f])
            curl["index"] = curl["index"] * (1 - point) + env * a["tap_flex"]
        elif kind == "grab":
            for f in FINGERS:
                curl[f] = curl[f] + env * (0.9 - curl[f])
            thumb_s = np.maximum(thumb_s, 0.6 * env)
            thumb_gap = np.where(env > 0, 0.035, thumb_gap)
        elif kind == "relax_curl":
            for f in FINGERS:
                curl[f] = curl[f] + env * (n["relax_curl"] - curl[f])
        elif kind == "swipe":
            A = (a["swipe_m"][0] + q["u"] * (a["swipe_m"][1] - a["swipe_m"][0])) * q["sign"]
            prog = smoothstep((t - start) / (end - start))
            back = smoothstep((t - end) / 0.8)  # drift back to rest afterwards, slowly
            wrist_off[:, 0] += A * (prog - back)
            env = ((prog > 0.15) & (prog < 0.85)).astype(float)
        elif kind == "reposition":
            A = (n["reposition_m"][0] + q["u"] * (n["reposition_m"][1] - n["reposition_m"][0])) * q["sign"]
            prog = smoothstep((t - start) / (end - start))
            back = smoothstep((t - end - 1.0) / 1.5)
            wrist_off[:, 0] += A * (prog - back)

        if kind in CLS:
            active = env >= (0.5 if kind == "tap" else 0.8)
            idx = np.flatnonzero(active)
            if len(idx):
                labels[idx] = CLS[kind]
                ref = int(idx[0]) if kind != "tap" else int(idx[np.argmax(env[idx])])
                events.append((CLS[kind], int(idx[0]), int(idx[-1]) + 1, ref))
        else:
            negatives.append((kind, int(start * fps), int(end * fps)))

    # Hand frame -> head frame: palm down, fingers forward, a right hand; then slow yaw, pitch and pronation.
    base = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # columns: x_h, y_h, z_h in the head frame
    yaw = smooth_noise(t, r, 2.0, np.radians(h["yaw_deg"]))
    pitch = smooth_noise(t, r, 2.0, np.radians(h["pitch_deg"]))
    roll = person.roll * (0.5 + 0.5 * smooth_noise(t, r, 3.0, 1.0))
    Rw = rot("y", yaw) @ rot("x", pitch) @ rot("z", roll) @ base
    wrist = person.wrist[None] + wrist_off

    local = np.zeros((T, 21, 3))
    for f in FINGERS:
        j = FIRST_JOINT[f]
        local[:, j : j + 4] = finger_chain(np.clip(curl[f], 0, 1), f, s)
    root = np.array(THUMB_ROOT)[None] * s[:, None]
    lengths = np.array(THUMB_LEN)[None] * s[:, None]
    d_open = np.array(THUMB_OPEN) / np.linalg.norm(THUMB_OPEN)
    open_chain = root[:, None] + np.cumsum(np.concatenate([np.zeros((T, 1, 3)), lengths[:, :, None] * d_open], axis=1), axis=1)[:, :4]
    toward = np.array([1.0, 0.0, -1.0]) / np.sqrt(2)
    contact = local[:, 8] + thumb_gap[:, None] * s[:, None] * toward
    target = open_chain[:, 3] + smoothstep(thumb_s)[:, None] * (contact - open_chain[:, 3])
    local[:, 1:5] = fabrik(root, lengths, target, open_chain)

    joints = wrist[:, None] + np.einsum("tij,tkj->tki", Rw, local)
    return Session(person, f"{person.uid}-s{k}", lighting, t, joints, labels, events, negatives)
