"""
The study: every design meets the same people, sessions, occlusions and detector mistakes.

Classifiers are trained on the train people only (each design on its own features, so the comparison is fair), then
frozen; the dev people are for building, the held-out people are run once after the claims are locked.
"""

from __future__ import annotations

import time

import numpy as np

from mhi import core
from mhi.pipeline import MLP, N_CLASSES, best_camera, mono_features, rule_probs, train_mlp, windowed
from mhi.world.hand import CLASSES, make_person, make_session
from mhi.world.rig import detect, make_rig


def sessions(world: dict, split: str):
    rig = make_rig(world)
    for i in range(world["users"][split]):
        person = make_person(world, split, i)
        for k in range(world["sessions_per_user"]):
            s = make_session(world, person, split, k)
            uv, conf, vis = detect(world, rig, s, split)
            yield s, uv, conf, vis


def features(world: dict, platform: dict, design: dict, s, uv, conf) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Frame features for one design, plus its 3D estimate when it has one."""
    rig = make_rig(world)
    if design["mode"] == "monocular":
        return mono_features(uv, conf, s.ts, best_camera(conf)), None, None
    p = core.params(platform["tracker"], **design["stages"])
    joints, valid, f = core.track(rig.intr, rig.R.reshape(-1, 9), rig.t, p, s.ts, uv.reshape(len(s.ts), len(rig.names), 21, 2), conf)
    return f, joints, valid


def train(world: dict, platform: dict) -> dict[str, MLP]:
    data = {name: ([], []) for name, d in platform["designs"].items() if d.get("classifier") != "rules"}
    for s, uv, conf, _ in sessions(world, "train"):
        for name in data:
            f, _, _ = features(world, platform, platform["designs"][name], s, uv, conf)
            data[name][0].append(windowed(f, platform["window"]))
            data[name][1].append(s.labels)
    return {name: train_mlp(np.concatenate(X), np.concatenate(y), platform["classifier"]) for name, (X, y) in data.items()}


def match(pred: list, truth: list, fps: int, ev: dict) -> tuple[list, list]:
    """Greedy one-to-one matching of detections to true gestures of the same class."""
    early, late = int(ev["early_s"] * fps), int(ev["late_s"] * fps)
    used = [False] * len(pred)
    matched = []
    for cls, a, b, ref in truth:
        hit = None
        for i, (pc, pa, _) in enumerate(pred):
            if not used[i] and pc == cls and a - early <= pa <= b + late:
                hit = i
                break
        if hit is not None:
            used[hit] = True
        matched.append((cls, ref, None if hit is None else pred[hit][1]))
    unmatched = [p for p, u in zip(pred, used) if not u]
    return matched, unmatched


def evaluate(world: dict, platform: dict, split: str, models: dict[str, MLP]) -> dict:
    fps, ev = world["fps"], platform["evaluation"]
    names = list(platform["designs"])
    acc = {
        n: {
            "tp": np.zeros(N_CLASSES),
            "fn": np.zeros(N_CLASSES),
            "fp": np.zeros(N_CLASSES),
            "lat": {c: [] for c in range(1, N_CLASSES)},
            "err": [],
            "avail": [],
            "jitter": [],
            "near": [0, 0],
            "user": {},
        }
        for n in names
    }
    minutes, frames, n_sessions, t0 = 0.0, 0, 0, time.perf_counter()
    lighting = {}
    for s, uv, conf, vis in sessions(world, split):
        n_sessions += 1
        minutes += len(s.ts) / fps / 60
        frames += len(s.ts)
        lighting[s.lighting] = lighting.get(s.lighting, 0) + 1
        enough = vis[:, :, 9].sum(axis=1) >= ev["in_view_cameras"]
        for name in names:
            d = platform["designs"][name]
            f, joints, valid = features(world, platform, d, s, uv, conf)
            probs = rule_probs(f, platform["rules"]) if d.get("classifier") == "rules" else models[name].probs(windowed(f, platform["window"]))
            pred = core.detect(probs, platform["detect"])
            matched, unmatched = match(pred, s.events, fps, ev)
            a = acc[name]
            u = a["user"].setdefault(s.person.uid, {"tp": np.zeros(N_CLASSES), "fn": np.zeros(N_CLASSES), "fp": np.zeros(N_CLASSES)})
            for cls, ref, start in matched:
                if start is None:
                    a["fn"][cls] += 1
                    u["fn"][cls] += 1
                else:
                    a["tp"][cls] += 1
                    u["tp"][cls] += 1
                    a["lat"][cls].append((start - ref) * 1000 / fps)
            for cls, _start, _ in unmatched:
                a["fp"][cls] += 1
                u["fp"][cls] += 1
            for kind, ns, ne in s.negatives:
                if kind == "near_pinch":
                    a["near"][1] += 1
                    a["near"][0] += any(c == 1 and ns <= st <= ne + int(ev["late_s"] * fps) for c, st, _ in unmatched)
            if joints is not None:
                m = enough[:, None] & valid
                e = np.linalg.norm(joints - s.joints, axis=-1)
                a["err"].append(e[m])
                a["avail"].append(valid[enough].all(axis=1).mean())  # frames with a complete 21-joint hand
                tip = joints[:, 8] - s.joints[:, 8]
                ok = valid[:-2, 8] & valid[1:-1, 8] & valid[2:, 8]
                acc2 = tip[2:] - 2 * tip[1:-1] + tip[:-2]
                a["jitter"].append(np.linalg.norm(acc2[ok], axis=-1))

    def f1(tp, fp, fn):
        p = tp / np.maximum(tp + fp, 1)
        r = tp / np.maximum(tp + fn, 1)
        return np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0), p, r

    out = {}
    for name in names:
        a = acc[name]
        F, P, Rr = f1(a["tp"], a["fp"], a["fn"])
        user_f1 = {uid: float(f1(u["tp"], u["fp"], u["fn"])[0][1:].mean()) for uid, u in sorted(a["user"].items())}
        r = {
            "macro_f1": float(F[1:].mean()),
            "per_class": {
                CLASSES[c]: {"f1": float(F[c]), "precision": float(P[c]), "recall": float(Rr[c]), "true": int(a["tp"][c] + a["fn"][c])}
                for c in range(1, N_CLASSES)
            },
            "false_per_min": float(a["fp"][1:].sum() / minutes),
            "false_pinch_per_min": float(a["fp"][1] / minutes),
            "near_pinch_triggered": float(a["near"][0] / max(a["near"][1], 1)),
            "pinch_latency_ms": float(np.median(a["lat"][1])) if a["lat"][1] else None,
            "latency_ms": float(np.median(np.concatenate([np.array(a["lat"][c]) for c in range(1, N_CLASSES)]))) if any(a["lat"].values()) else None,
            "per_user_macro_f1": user_f1,
        }
        if a["err"]:
            err = np.concatenate(a["err"])
            r.update(
                {
                    "mpjpe_mm": float(err.mean() * 1000),
                    "p95_mm": float(np.percentile(err, 95) * 1000),
                    "availability": float(np.mean(a["avail"])),
                    "tip_jitter_mm": float(np.sqrt(np.mean(np.concatenate(a["jitter"]) ** 2)) * 1000),
                }
            )
        out[name] = r
    lead = platform["lead"]
    compare = {}
    for name in names:
        if name == lead:
            continue
        lu, ou = out[lead]["per_user_macro_f1"], out[name]["per_user_macro_f1"]
        compare[f"{lead}_vs_{name}"] = {
            "macro_f1_gain": out[lead]["macro_f1"] - out[name]["macro_f1"],
            "users_better": int(sum(lu[u] > ou[u] for u in lu)),
            "users": len(lu),
        }
    true_counts = {CLASSES[c]: int(acc[lead]["tp"][c] + acc[lead]["fn"][c]) for c in range(1, N_CLASSES)}
    return {
        "split": split,
        "seed": world["seeds"][split],
        "users": world["users"][split],
        "sessions": n_sessions,
        "frames": frames,
        "minutes": round(minutes, 2),
        "gestures": true_counts,
        "lighting": lighting,
        "designs": out,
        "compare": compare,
        "seconds": round(time.perf_counter() - t0, 1),
    }


def derived(r: dict, lead: str) -> dict:
    d = r["designs"]
    L = d[lead]
    return {
        "false_pinch_ratio_mono": L["false_pinch_per_min"] / max(d["monocular"]["false_pinch_per_min"], 1e-9),
        "mpjpe_reduction_vs_naive": 1 - d["robust"]["mpjpe_mm"] / d["naive_dlt"]["mpjpe_mm"],
        "availability_gain_skeleton": d["full_no_filter"]["availability"] - d["robust"]["availability"],
        "jitter_reduction_filter": 1 - L["tip_jitter_mm"] / d["full_no_filter"]["tip_jitter_mm"],
        "macro_f1_gain_vs_rules": L["macro_f1"] - d["full_rules"]["macro_f1"],
        "macro_f1_gain_vs_mono": L["macro_f1"] - d["monocular"]["macro_f1"],
    }
