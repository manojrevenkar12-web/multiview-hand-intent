"""Check that a rerun of the study matches the committed results.

On one machine a rerun is bit-for-bit identical. On another CPU the vectorised maths rounds differently in the last
bits. With the committed classifiers that barely matters, so every number must land within a tight tolerance; when the
classifiers are retrained there, training follows another rounding path and a few events move, so the check asks for
the same claim verdicts and the headline numbers within the `retrained` tolerance (configs/platform.yml).
"""

from __future__ import annotations

import fnmatch

from mhi.study.claims import evaluate


def _leaves(d, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _leaves(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from _leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, d


def check(committed: dict, rerun: dict, claims: list, tol: dict) -> dict:
    a = dict(_leaves({k: v for k, v in committed.items() if k != "seconds"}))
    b = dict(_leaves({k: v for k, v in rerun.items() if k != "seconds"}))
    problems, identical, worst = [], True, (0.0, "")
    if a.keys() != b.keys():
        problems.append(f"keys differ: {sorted(a.keys() ^ b.keys())[:5]}")
    only = tol.get("only")
    for key in sorted(a.keys() & b.keys()):
        if only and key.split(".")[0] not in tol["exact"] and not any(fnmatch.fnmatch(key, pat) for pat in only):
            continue
        x, y = a[key], b[key]
        if x == y:
            continue
        identical = False
        top = key.split(".")[0].split("[")[0]
        if top in tol["exact"] or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (x, y)):
            problems.append(f"{key}: {x} != {y} (must match exactly)")
            continue
        gap = abs(x - y)
        rel = gap / max(abs(x), abs(y))
        if rel > worst[0]:
            worst = (rel, key)
        if gap > max(tol["abs_tol"], tol["rel_tol"] * max(abs(x), abs(y))):
            problems.append(f"{key}: {x} vs {y}")
    va = {e["id"]: e["holds"] for e in evaluate(committed, claims)}
    vb = {e["id"]: e["holds"] for e in evaluate(rerun, claims)}
    for cid in va:
        if va[cid] != vb.get(cid):
            problems.append(f"claim {cid}: {va[cid]} committed, {vb.get(cid)} on rerun")
    return {"identical": identical, "ok": not problems, "problems": problems, "worst_rel": round(worst[0], 6), "worst_key": worst[1]}
