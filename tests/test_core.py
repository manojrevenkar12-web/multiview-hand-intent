"""The C++ core through its Python bindings, against independent numpy references."""

import numpy as np
import pytest
import yaml

from mhi import core
from mhi.cli import ROOT
from mhi.pipeline import MLP, train_mlp, windowed
from mhi.world.hand import make_person, make_session
from mhi.world.rig import make_rig, project

WORLD = yaml.safe_load((ROOT / "configs/world.yml").read_text())
PLATFORM = yaml.safe_load((ROOT / "configs/platform.yml").read_text())


@pytest.fixture(scope="module")
def rig():
    return make_rig(WORLD)


@pytest.fixture(scope="module")
def clean_session(rig):
    """A short session seen without noise, dropouts, outliers or calibration drift."""
    w = yaml.safe_load(yaml.safe_dump(WORLD))
    w["session_seconds"] = 8
    s = make_session(w, make_person(w, "dev", 0), "dev", 0)
    uv, z = project(rig.R, rig.t, rig.intr, s.joints)
    conf = ((z > 0.02) & (uv[..., 0] > 0) & (uv[..., 0] < rig.width) & (uv[..., 1] > 0) & (uv[..., 1] < rig.height)).astype(float)
    return s, uv * conf[..., None], conf


def test_projection_matches_numpy(rig):
    X = np.array([0.05, 0.22, 0.38])
    uv, _ = project(rig.R, rig.t, rig.intr, X[None, None])
    for c in range(len(rig.names)):
        out = np.zeros(2)
        core.lib().mhi_project(core._c(rig.intr[c]), core._c(rig.R[c].ravel()), core._c(rig.t[c]), core._c(X), out)
        assert np.allclose(out, uv[0, c, 0], atol=1e-9)


def test_triangulation_is_exact_without_noise_and_rejects_an_outlier(rig):
    X = np.array([0.1, 0.25, 0.4])
    uv, _ = project(rig.R, rig.t, rig.intr, X[None, None])
    uv = uv[0, :, 0].copy()
    conf = np.ones(len(rig.names))
    p = core.params(PLATFORM["tracker"], robust=1, skeleton=1, filter=1)
    n, Y = core.triangulate(rig.intr, rig.R.reshape(-1, 9), rig.t, uv.ravel(), conf, p)
    assert n == 4 and np.allclose(Y, X, atol=1e-7)
    uv[2] += [70.0, -40.0]
    n, Y = core.triangulate(rig.intr, rig.R.reshape(-1, 9), rig.t, uv.ravel(), conf, p)
    assert n == 3 and np.allclose(Y, X, atol=1e-7)
    naive = core.params(PLATFORM["tracker"], robust=0, skeleton=0, filter=0)
    _, Z = core.triangulate(rig.intr, rig.R.reshape(-1, 9), rig.t, uv.ravel(), conf, naive)
    assert np.linalg.norm(Z - X) > 1e-3


def test_tracker_recovers_the_true_hand_from_clean_views(rig, clean_session):
    s, uv, conf = clean_session
    p = core.params(PLATFORM["tracker"], robust=1, skeleton=1, filter=0)
    joints, valid, feats = core.track(rig.intr, rig.R.reshape(-1, 9), rig.t, p, s.ts, uv, conf)
    seen2 = conf.sum(axis=1) >= 2
    err = np.linalg.norm(joints - s.joints, axis=-1)[valid & seen2]
    assert err.max() < 1e-6
    assert valid.mean() > 0.95 and np.isfinite(feats[valid.all(axis=1)]).all()


def test_filter_smooths_noise_but_follows_motion(rig, clean_session):
    s, uv, conf = clean_session
    rngn = np.random.default_rng(0)
    noisy = uv + rngn.normal(0, 1.5, uv.shape) * conf[..., None]
    errs = {}
    for f in (0, 1):
        p = core.params(PLATFORM["tracker"], robust=1, skeleton=1, filter=f)
        j, v, _ = core.track(rig.intr, rig.R.reshape(-1, 9), rig.t, p, s.ts, noisy, conf)
        errs[f] = np.linalg.norm(j - s.joints, axis=-1)[v].mean()
    assert errs[1] < errs[0]


def test_hidden_thumb_tip_seen_by_one_camera_lands_on_its_ray(rig, clean_session):
    s, uv, conf = clean_session
    conf = conf.copy()
    conf[200:, 1:, 4] = 0  # from frame 200 only camera 0 sees the thumb tip
    p = core.params(PLATFORM["tracker"], robust=1, skeleton=1, filter=0)
    j, v, _ = core.track(rig.intr, rig.R.reshape(-1, 9), rig.t, p, s.ts, uv * conf[..., None], conf)
    seen = conf[200:, 0, 4] > 0
    err = np.linalg.norm(j[200:, 4] - s.joints[200:, 4], axis=-1)[seen & v[200:, 4]]
    assert v[200:, 4][seen].mean() > 0.95
    assert np.median(err) < 0.002  # bone-length completion, not a stale copy


def test_cpp_classifier_matches_numpy():
    rngn = np.random.default_rng(1)
    X = rngn.normal(size=(500, 12))
    y = (X[:, 0] > 0).astype(int) + 2 * (X[:, 1] > 1)
    m = train_mlp(X, y, {**PLATFORM["classifier"], "epochs": 2, "hidden": 8})
    P = m.probs(X[:20])
    for i in range(20):
        assert np.allclose(core.mlp_forward(X[i], m.mean, m.std, m.W1, m.b1, m.W2, m.b2), P[i], atol=1e-12)
    m2 = MLP(**{k: np.array(v) for k, v in m.to_json().items()})
    assert np.allclose(m2.probs(X), m.probs(X), atol=1e-8)


def test_classifier_training_is_deterministic():
    rngn = np.random.default_rng(2)
    X, y = rngn.normal(size=(300, 6)), rngn.integers(0, 5, 300)
    cfg = {**PLATFORM["classifier"], "epochs": 1}
    assert np.array_equal(train_mlp(X, y, cfg).W1, train_mlp(X, y, cfg).W1)


def test_detection_hysteresis_confirm_and_refractory():
    T = 120
    p = np.zeros((T, 5))
    p[:, 0] = 1
    for a, b in [(10, 30), (35, 50), (80, 81), (90, 110)]:
        p[a:b] = [0.05, 0.95, 0, 0, 0]
    ev = core.detect(p, {"open": 0.8, "close": 0.2, "confirm": 3, "refractory": 30})
    # (35, 50) falls inside the refractory period of the first event; (80, 81) is too short to confirm.
    assert ev == [(1, 12, 30), (1, 92, 110)]


def test_window_marks_missing_frames():
    f = np.arange(20.0).reshape(10, 2)
    f[3] = np.nan
    w = windowed(f, 3)
    assert w.shape == (10, 9)
    assert w[3, 2] == 0 and w[4, 5] == 0 and w[5, 8] == 0 and w[6, 2] == 1
