"""The simulated world keeps its own physics, and the study keeps its own discipline."""

import copy
import json

import numpy as np
import pytest
import yaml

from mhi import cli
from mhi.study.claims import evaluate
from mhi.study.reproduce import check
from mhi.study.run import match
from mhi.world.hand import CLS, make_person, make_session
from mhi.world.rig import detect, make_rig

WORLD = yaml.safe_load((cli.ROOT / "configs/world.yml").read_text())
PARENT = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]


@pytest.fixture(scope="module")
def session():
    w = copy.deepcopy(WORLD)
    w["session_seconds"] = 20
    p = make_person(w, "dev", 3)
    return w, p, make_session(w, p, "dev", 1)


def test_bones_keep_their_length(session):
    _, _, s = session
    for j in range(1, 21):
        L = np.linalg.norm(s.joints[:, j] - s.joints[:, PARENT[j]], axis=-1)
        assert L.std() < 1e-9, j


def test_pinches_close_and_near_pinches_stop_short(session):
    w, p, s = session
    gap = np.linalg.norm(s.joints[:, 4] - s.joints[:, 8], axis=-1)
    for cls, _a, _b, ref in s.events:
        if cls == CLS["pinch"]:
            assert gap[ref] < 0.02
    for kind, a, b in s.negatives:
        if kind == "near_pinch":
            assert gap[a:b].min() > 0.015


def test_world_is_keyed(session):
    w, p, s = session
    again = make_session(w, make_person(w, "dev", 3), "dev", 1)
    assert np.array_equal(again.joints, s.joints) and again.events == s.events
    rig = make_rig(w)
    a, b = detect(w, rig, s, "dev"), detect(w, rig, again, "dev")
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_detector_failure_modes_are_present(session):
    w, _, s = session
    uv, conf, vis = detect(w, make_rig(w), s, "dev")
    assert 0.6 < (conf > 0).mean() < 0.99
    assert ((conf > 0) & ~vis).sum() == 0  # nothing reported that the camera could not see


def test_matching_is_one_to_one():
    truth = [(1, 100, 130, 105), (2, 300, 320, 310)]
    pred = [(1, 98, 140), (1, 110, 140), (2, 500, 520)]
    matched, unmatched = match(pred, truth, 60, {"early_s": 0.15, "late_s": 0.25})
    assert matched == [(1, 105, 98), (2, 310, None)]
    assert unmatched == [(1, 110, 140), (2, 500, 520)]


def test_claims_need_every_check():
    r = {"a": {"x": 1.0, "y": 2.0}}
    claims = [
        {"id": "both", "text": "", "checks": [{"path": "a.x", "op": "<", "ref": "a.y"}, {"path": "a.y", "op": ">=", "value": 3}]},
        {"id": "one", "text": "", "checks": [{"path": "a.x", "op": "<", "ref": "a.y", "factor": 1.0, "add": -0.5}]},
    ]
    ev = evaluate(r, claims)
    assert [e["holds"] for e in ev] == [False, True]


def test_reproduction_tolerates_rounding_but_not_flipped_claims():
    committed = json.loads((cli.RES / "dev.json").read_text())
    claims = cli.load("claims")["claims"]
    tol = cli.load("platform")["reproduction"]["frozen"]
    assert check(committed, copy.deepcopy(committed), claims, tol)["identical"]
    nudged = copy.deepcopy(committed)
    nudged["designs"]["full"]["mpjpe_mm"] *= 1.001
    r = check(committed, nudged, claims, tol)
    assert r["ok"] and not r["identical"]
    flipped = copy.deepcopy(committed)
    flipped["designs"]["full"]["mpjpe_mm"] = 12.0
    assert not check(committed, flipped, claims, tol)["ok"]
    loose = cli.load("platform")["reproduction"]["retrained"]
    moved = copy.deepcopy(committed)
    moved["designs"]["full"]["macro_f1"] -= 0.02  # retraining moved a few events: fine if no verdict flips
    assert check(committed, moved, claims, loose)["ok"]
    far = copy.deepcopy(committed)
    far["designs"]["full"]["macro_f1"] -= 0.05
    assert not check(committed, far, claims, loose)["ok"]
    more = copy.deepcopy(committed)
    more["sessions"] += 1
    assert not check(committed, more, claims, tol)["ok"]


def test_heldout_refuses_without_a_matching_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "RES", tmp_path)
    assert cli.main(["heldout"]) == 1  # no lock
    (tmp_path / "heldout.json").write_text("{}")
    assert cli.main(["lock"]) == 1  # held-out already seen: the lock cannot move
