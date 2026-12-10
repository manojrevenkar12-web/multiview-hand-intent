"""
mhi: run the study.

  mhi dev         train the classifiers on the train people, evaluate every design on the dev people (--frozen: reuse them)
  mhi claims      evaluate the pre-registered claims (configs/claims.yml) on the dev results
  mhi lock        freeze the claims, the dev results and the trained classifiers before the held-out run
  mhi heldout     evaluate the frozen designs on the held-out people, exactly once
  mhi readme      generate README.md and docs/charts from the results
  mhi export      write the dashboard's data file
  mhi bench       time the C++ tracker per frame (results/bench.json; machine-dependent, not part of the study)
  mhi reproduce   compare a fresh dev run with a committed one (bit for bit on one machine, within tolerance across)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"


def load(name: str) -> dict:
    return yaml.safe_load((ROOT / f"configs/{name}.yml").read_text())


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _models_from_json(d: dict):
    from mhi.pipeline import MLP

    return {k: MLP(**{f: np.array(v) for f, v in m.items()}) for k, m in d.items()}


def _evaluate(split: str, models) -> dict:
    from mhi.study.run import derived, evaluate

    platform = load("platform")
    r = evaluate(load("world"), platform, split, models)
    r["derived"] = derived(r, platform["lead"])
    return r


def cmd_dev(a) -> int:
    from mhi.study.run import train

    if not getattr(a, "frozen", False):
        models = train(load("world"), load("platform"))
        _write(RES / "models.json", {k: m.to_json() for k, m in models.items()})
    # Evaluate with the models as saved, so the held-out run uses exactly what dev used.
    r = _evaluate("dev", _models_from_json(json.loads((RES / "models.json").read_text())))
    _write(RES / "dev.json", r)
    print(
        f"dev: {r['users']} people, {r['sessions']} sessions, {r['minutes']:.0f} min, {sum(r['gestures'].values())} gestures, {len(r['designs'])} designs, {r['seconds']} s"
    )
    return 0


def _report(split: str) -> int:
    from mhi.study.claims import evaluate

    r = json.loads((RES / f"{split}.json").read_text())
    ev = evaluate(r, load("claims")["claims"])
    _write(RES / f"claims-{split}.json", {"split": split, "held": sum(e["holds"] for e in ev), "total": len(ev), "claims": ev})
    for e in ev:
        print(("HOLDS " if e["holds"] else "FAILS ") + e["id"] + "  " + "; ".join(f"{c['lhs']} {c['op']} {c['rhs']}" for c in e["checks"]))
    print(f"{sum(e['holds'] for e in ev)}/{len(ev)} claims hold on {split}")
    return 0 if all(e["holds"] for e in ev) else 1


def cmd_claims(_a) -> int:
    return _report("dev")


def _lock_record() -> dict:
    return {"claims": _sha(ROOT / "configs/claims.yml"), "dev": _sha(RES / "dev.json"), "models": _sha(RES / "models.json")}


def cmd_lock(_a) -> int:
    if (RES / "heldout.json").exists():
        print("held-out results exist already; the lock cannot move")
        return 1
    if _report("dev"):
        print("refusing to lock: not every claim holds on dev")
        return 1
    _write(RES / "heldout.lock", _lock_record())
    print("locked:", _lock_record())
    return 0


def cmd_heldout(_a) -> int:
    lock = RES / "heldout.lock"
    if not lock.exists():
        print("run `mhi lock` first")
        return 1
    if (RES / "heldout.json").exists():
        print("the held-out people have been seen once already; that run stands")
        return 1
    if json.loads(lock.read_text()) != _lock_record():
        print("claims, dev results or classifiers changed after the lock")
        return 1
    r = _evaluate("heldout", _models_from_json(json.loads((RES / "models.json").read_text())))
    _write(RES / "heldout.json", r)
    print(f"held-out: {r['users']} people, {r['sessions']} sessions, {r['seconds']} s")
    _report("heldout")
    return 0


def cmd_readme(_a) -> int:
    from mhi.report.readme import render

    render(ROOT)
    print("README.md and docs/charts regenerated")
    return 0


def cmd_export(_a) -> int:
    from mhi.report.export import export

    export(ROOT)
    print("dashboard/public/data/results.json written")
    return 0


def cmd_bench(_a) -> int:
    exe = ROOT / "build" / "mhi_bench"
    runs = [json.loads(subprocess.run([str(exe), "6000"], capture_output=True, text=True, check=True).stdout) for _ in range(5)]
    us = sorted(r["us_per_frame"] for r in runs)
    _write(RES / "bench.json", {"frames": runs[0]["frames"], "cameras": runs[0]["cameras"], "us_per_frame_median": us[2], "runs": us})
    print(f"tracker: {us[2]} us per frame (median of 5)")
    return 0


def cmd_reproduce(a) -> int:
    from mhi.study.reproduce import check

    committed = json.loads(Path(a.committed).read_text())
    rerun = json.loads((RES / "dev.json").read_text())
    r = check(committed, rerun, load("claims")["claims"], load("platform")["reproduction"][a.mode])
    if r["identical"]:
        print("dev study reproduced bit for bit")
    else:
        print(f"dev study reproduced within tolerance: largest relative gap {r['worst_rel']} ({r['worst_key']})")
    for p in r["problems"]:
        print("DIFFERS " + p)
    return 0 if r["ok"] else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="mhi", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    cmds = {
        "dev": cmd_dev,
        "claims": cmd_claims,
        "lock": cmd_lock,
        "heldout": cmd_heldout,
        "readme": cmd_readme,
        "export": cmd_export,
        "bench": cmd_bench,
        "reproduce": cmd_reproduce,
    }
    for name in cmds:
        sp = sub.add_parser(name)
        if name == "reproduce":
            sp.add_argument("committed", help="a committed dev.json to compare the fresh results/dev.json with")
            sp.add_argument("--mode", choices=["frozen", "retrained"], default="frozen", help="were the classifiers retrained for the fresh run?")
        if name == "dev":
            sp.add_argument("--frozen", action="store_true", help="evaluate with the committed classifiers instead of retraining them")
    a = p.parse_args(argv)
    return cmds[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
