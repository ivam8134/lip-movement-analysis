import numpy as np

from lipmotion.landmarks import INNER_LIP, LIP_INDICES, OUTER_LIP
from lipmotion.smoothing import OneEuroFilter


def test_lip_indices_are_unique_and_complete():
    assert len(OUTER_LIP) == 20
    assert len(INNER_LIP) == 20
    assert len(set(LIP_INDICES)) == 40
    assert all(0 <= i < 468 for i in LIP_INDICES)


def test_first_value_passes_through():
    f = OneEuroFilter()
    x = np.array([[10.0, 20.0], [30.0, 40.0]])
    assert np.allclose(f(x, 0.0), x)


def test_filter_reduces_jitter_on_still_signal():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    true = np.full((40, 2), 100.0)
    raw, smooth = [], []
    for i in range(300):
        noisy = true + rng.normal(0, 2.0, true.shape)
        raw.append(noisy)
        smooth.append(f(noisy, i / 30))
    raw_err = np.abs(np.array(raw[30:]) - true).mean()
    smooth_err = np.abs(np.array(smooth[30:]) - true).mean()
    assert smooth_err < 0.5 * raw_err


def test_filter_follows_a_step():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.05)
    out = None
    for i in range(60):
        x = np.array([0.0]) if i < 10 else np.array([50.0])
        out = f(x, i / 30)
    assert abs(out[0] - 50.0) < 1.0


def test_reset_restarts_from_new_value():
    f = OneEuroFilter()
    f(np.array([0.0]), 0.0)
    f.reset()
    assert f(np.array([99.0]), 1.0)[0] == 99.0
