"""Write the dashboard's data file, including one recorded stretch of hand for the replay view."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from mhi.report.readme import LEAD, ORDER, SHORT


def _replay(root: Path) -> dict:
    """Four seconds around a pinch: true hand, tracked hand and class probabilities, projected for drawing."""
    from mhi import core
    from mhi.cli import _models_from_json
    from mhi.pipeline import windowed
    from mhi.study.run import features, sessions

    world = yaml.safe_load((root / "configs/world.yml").read_text())
    platform = yaml.safe_load((root / "configs/platform.yml").read_text())
    world = {**world, "users": {**world["users"], "dev": 1}}
    s, uv, conf, _ = next(iter(sessions(world, "dev")))
    model = _models_from_json(json.loads((root / "results/models.json").read_text()))[LEAD]
    f, joints, valid = features(world, platform, platform["designs"][LEAD], s, uv, conf)
    probs = model.probs(windowed(f, platform["window"]))
    events = core.detect(probs, platform["detect"])
    ref = next(e[3] for e in s.events if e[0] == 1)
    a, b = max(0, ref - 120), min(len(s.ts), ref + 120)
    step = 2

    def flat(X):  # look at the hand from the wearer's eye: x right, y down
        return np.round(X[a:b:step, :, :2] * 1000, 1).tolist()

    return {
        "fps": world["fps"] / step,
        "truth": flat(s.joints),
        "tracked": flat(np.where(valid[..., None], joints, np.nan)),
        "probs": np.round(probs[a:b:step], 3).tolist(),
        "labels": s.labels[a:b:step].tolist(),
        "events": [[c, (st - a) // step, (en - a) // step] for c, st, en in events if a <= st < b],
    }


def export(root: Path) -> None:
    res = root / "results"
    split = "heldout" if (res / "heldout.json").exists() else "dev"
    r = json.loads((res / f"{split}.json").read_text())
    cl = json.loads((res / f"claims-{split}.json").read_text()) if (res / f"claims-{split}.json").exists() else None
    bench = json.loads((res / "bench.json").read_text()) if (res / "bench.json").exists() else None
    platform = yaml.safe_load((root / "configs/platform.yml").read_text())
    data = {
        "split": split,
        "order": ORDER,
        "short": SHORT,
        "labels": {k: platform["designs"][k]["label"] for k in ORDER},
        "notes": {k: platform["designs"][k]["note"] for k in ORDER},
        "lead": LEAD,
        "results": r,
        "claims": cl,
        "bench": bench,
        "replay": _replay(root),
    }
    out = root / "dashboard/public/data/results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False).replace("NaN", "null"))
