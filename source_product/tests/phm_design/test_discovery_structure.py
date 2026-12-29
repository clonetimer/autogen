"""Information diagnostics with irregular relative clocks and segmented observations."""
import json

import numpy as np
import pytest

from phm_design.discovery.structure import describe


def _run(x, t=None, s=None, **kwargs):
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    n, c = x.shape
    sources = [{"group": "group", "channels": [f"v{i}" for i in range(c)]}]
    return describe(np.arange(n) if t is None else t, x, np.zeros(n, int) if s is None else s,
                    sources, **kwargs)


def test_constant_and_discontinuous_inputs_have_no_synthetic_correlations():
    r = _run(np.full((130, 2), 0.103), s=np.arange(130))
    assert r["scope"] == "TRAIN_ONLY" and r["records"] == 130
    assert r["adjacent_pairs"] == 0 and r["block_count"] == 0
    for key in ("level_correlation", "difference_correlation", "slow_correlation", "fast_correlation"):
        assert r[key] == [[None, None], [None, None]]
    for c in r["channels"]:
        assert c["repeat_fraction"] is c["transition_fraction"] is c["increment_std"] is None
        assert c["longest_plateau"] == 1 and c["unique"] == 1
        assert c["periodicity"] is c["step"] is None
        for lag in c["lags"]:
            assert lag["level_r"] is lag["mae"] is lag["median_seconds"] is None
            assert lag["pairs"] == lag["difference_pairs"] == 0
    assert not r["lag_controls"]
    assert r["groups"][0]["common_fraction"] is None
    json.dumps(r, allow_nan=False)


def test_lags_and_derived_differences_are_bounded_by_segment():
    s = np.repeat(np.arange(2), 5)
    t = np.r_[np.arange(5), 100+np.arange(5)]
    x = np.array([0, 0, 1, 1, 2, 999, 999, 1000, 1000, 1001])
    c = _run(x, t, s)["channels"][0]
    assert c["adjacent_pairs"] == 8 and c["transitions"] == 4
    assert c["longest_plateau"] == 2 and c["repeat_fraction"] == .5
    assert c["step"] is None  # huge hole in the observed levels
    lag1, lag2, lag4, lag8 = c["lags"]
    assert lag1["pairs"] == 8 and lag1["difference_pairs"] == 6
    assert lag1["difference_r"] == pytest.approx(-1.) and lag1["mae"] == .5
    assert lag2["median_seconds"] == 2 and lag2["difference_r"] == pytest.approx(1.)
    assert lag4["pairs"] == 2 and lag4["mae"] == 2
    assert lag8["pairs"] == 0


def test_levels_and_plateaus_with_rounding():
    x = [0, 0.1000001, .2, .2, .2, .2, .2, .3, .3, .3]
    c = _run(x, s=[0]*4+[1]*6)["channels"][0]
    assert c["longest_plateau"] == 3 and c["unique"] == 4
    assert c["step"] == pytest.approx(.1)
    assert c["transitions"] == 3 and c["transition_fraction"] == 3/8
    assert c["repeat_fraction"] == 5/8
    assert _run([0, 0.9, 1.12])["channels"][0]["step"] is None


def test_group_common_mode_removes_offset_and_scale_and_skips_constants():
    samples = np.arange(140)
    x = np.c_[samples, 10-3*samples, np.ones_like(samples), samples]
    docs = [{"group":"first", "channels":["x", "b","const"]},
            {"group":"second", "channels":["d"]}]
    result = describe(samples*5, x, np.zeros(len(x), int), docs)
    a, b = result["groups"]
    assert a["active"] == 2 and a["common_fraction"] == pytest.approx(1.)
    assert a["loadings"][0] * a["loadings"][1] < 0
    assert a["residual_std"] == pytest.approx([0, 0, 0], abs=1e-12)
    assert b["common_fraction"] is b["periodicity"] is None
    assert result["channels"][0]["slope_per_hour"] == pytest.approx(720)
    assert result["channels"][1]["mean_shift"] == pytest.approx(-210)
    assert result["channels"][0]["periodicity"] is None
    assert result["level_correlation"][0][1] == pytest.approx(-1.)


def test_block_mean_and_fast_residual_show_opposite_effects():
    z = np.repeat(np.arange(8)*10, 32)
    noise = np.tile([-1, 1], len(z)//2)
    r = _run(np.c_[z+noise, z-noise])
    assert r["level_correlation"][0][1] > .99
    assert r["slow_correlation"][0][1] == pytest.approx(1.)
    assert r["fast_correlation"][0][1] == pytest.approx(-1.)
    assert r["block_count"] == 8
    # Every short segment is incomplete, including the last one.
    split = _run(np.c_[z+noise, z-noise], s=np.arange(len(z))//24)
    assert split["block_count"] == 0 and split["fast_correlation"][0][1] is None


@pytest.mark.parametrize("k", [-4, 2, 0])
def test_direction_of_increment_shift_and_half_controls(k):
    rng = np.random.default_rng(901)
    x = rng.standard_normal(360)
    y = np.roll(x, k)
    r = _run(np.c_[x,y])
    pair, = r["lag_controls"]
    assert pair["left"] == "v0" and pair["right"] == "v1" and pair["lag"] == k
    assert pair["pairs"] == 359-abs(k)
    for key in ("r", "early_r", "late_r"):
        assert pair[key] == pytest.approx(1.)
    if k:
        assert abs(pair["zero_r"]) < .2


def test_elapsed_sinusoid_replicates_despite_drift_and_uneven_clock():
    t = np.cumsum(np.random.default_rng(20).uniform(.8, 1.2, 1700))
    t[1190:] += 220.
    s = np.cumsum(np.r_[0, np.diff(t)>2])
    signal = 4 + .05*t + 1.5 * np.sin(2*np.pi*t/120)
    x = np.c_[signal, signal*.5-23]
    result = _run(x, t, s)
    for row in result["groups"]+result["channels"]:
        q = row["periodicity"]
        assert q["period_s"] == pytest.approx(120, rel=.01)
        assert q["power"] > .94 and q["control_power"] < q["power"]
        assert q["replicated"]
    assert result == _run(x, t, s)
    json.dumps(result, allow_nan=False)


def test_unstable_frequency_is_not_reported_as_replicated():
    t = np.arange(1024)
    x = np.sin(2*np.pi*t / np.where(t < 512, 128, 32))
    period = _run(x)["channels"][0]["periodicity"]
    assert period["early_period_s"] == pytest.approx(128,rel=.03)
    assert period["late_period_s"] == pytest.approx(32,rel=.03)
    assert not period["replicated"]


def test_full_slice_audited_separately_from_train_prefix():
    x = np.arange(5600)
    y = np.sin(x/100.)
    before = _run(y[:4200])
    y[4200:] = 101
    assert _run(y[:4200]) == before
    full = _run(y, scope="FULL_DESCRIPTIVE")
    assert full["scope"] == "FULL_DESCRIPTIVE"
    assert full["channels"][0]["max"] > before["channels"][0]["max"]
    assert full["diagnostic_utility"] == "UNKNOWN" and full["labels_used"] is False


@pytest.mark.parametrize("t,x,s", [
    ([1,1,2],[1,2,3],[0,0,0]),
    ([1,2,3],[1,2,float("inf")],[0,0,0]),
    ([1,2,3],[1,2,3],[0,1,0]),
    ([1,2,float("nan")],[1,2,3],[0,0,0]),
    ([1,2,3],[1,2,3],[0,0]),
    ([1],[2],[0])
])
def test_malformed_inputs_are_rejected(t,x,s):
    with pytest.raises(ValueError,match="STRUCTURE_INPUT"):
        _run(x,t,s)


def test_channel_identity_and_scope():
    with pytest.raises(ValueError, match="STRUCTURE_SCOPE"):
        _run([1,2],scope="AUTO")
    with pytest.raises(ValueError, match="STRUCTURE_CHANNELS"):
        describe([1,2], [[1,2],[2,3]], [0,0], [dict(group="b",channels=["s","s"])])
    with pytest.raises(ValueError, match="STRUCTURE_SOURCES"):
        describe([1,2], [[1],[2]], [0,0], [])
