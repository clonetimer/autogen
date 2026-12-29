"""Synthetic train-only evidence and aliasing checks for the information graph."""
import copy
import json

import numpy as np
import pytest

from phm_design.io import digest
from phm_design.mechanism.statistics import discover, validate_observations


def _observe(x, y, *, units=None, segments=None, end=None):
    report = discover(["A", "B"], units or ["bar", "bar"], np.column_stack([x, y]),
                      np.zeros(len(x), int) if segments is None else segments,
                      train_end=len(x) if end is None else end)
    loaded = json.loads(json.dumps(report, allow_nan=False))
    assert validate_observations(loaded) == report
    return report


def _rehash(report):
    report["artifact_sha256"] = digest({k: v for k, v in report.items() if k != "artifact_sha256"})


def test_train_prefix_changes_and_time_boundaries_are_committed_suffix_isolation():
    values = np.random.default_rng(12).random(size=(256, 2))
    segments = np.arange(256) // 40
    report = _observe(*values.T, segments=segments, end=180)
    original = values.copy()
    assert report == _observe(*values[:180].T, segments=segments[:180])
    assert report == discover(["A", "B"], ["bar", "bar"], np.asfortranarray(values), segments,
                              train_end=180)
    np.testing.assert_array_equal(original, values)
    values[180:] = np.inf
    segments[180:] = -2
    assert report == _observe(*values.T, segments=segments, end=180)
    values[12, 0] -= 3
    changed = _observe(*values.T, segments=segments, end=180)
    assert changed["train_sha256"] != report["train_sha256"]
    segments[179] += 1
    assert changed["train_sha256"] != _observe(*values.T, segments=segments, end=180)["train_sha256"]


def test_sufficient_support_and_variance_gate():
    x = np.arange(128, dtype=float)
    for y in (np.ones(128), np.full(128, np.nan), np.full(128, .103), 1e-17*x):
        assert not _observe(x, y)["links"]
    assert not _observe(x, x, end=63)["links"]
    assert _observe(x, x, end=64)["links"][0]["metrics"]["scale"] == "exact"
    one_column = discover(["only"], ["m"], x[:, None], np.zeros(len(x), int), train_end=100)
    assert validate_observations(one_column)["links"] == []


def test_missing_gaps_and_segment_edges_are_not_paired():
    x = np.arange(160, dtype=float)
    y = x.copy()
    y[[13, 14, 90]] = np.nan
    seg = np.repeat([3, 7], 80)
    link, = _observe(x, y, segments=seg)["links"]
    m = link["metrics"]
    assert m["scale"] == "exact" and m["pairs"] == 157
    assert m["difference_pairs"] == 153 and m["difference_r"] is None
    assert m["slow_method"] == "block32" and m["slow_groups"] == 2
    assert m["slow_r"] is None
    y[:32] = np.nan
    assert _observe(x, y)["links"][0]["kind"] == "association"
    y[:84] = np.nan
    assert not _observe(x, y)["links"]


def test_near_alias_requires_same_units_absolute_agreement_and_short_term_coupling():
    rng = np.random.default_rng(431)
    x = rng.normal(20, .4, 1000)
    y = x + rng.normal(0, .001, len(x))
    link, = _observe(x, y)["links"]
    assert link["kind"] == "alias" and link["metrics"]["scale"] == "near"
    assert _observe(x, y, units=["bar", "psi"])["links"][0]["kind"] == "association"
    for other in (-x, x*2, x+1.0, 100-x):
        assert _observe(x, other)["links"][0]["kind"] == "association"
    y[450] += 0.15
    outlier = _observe(x, y)["links"][0]
    assert outlier["metrics"]["max_error_sd"] > .1
    assert outlier["kind"] == "association"
    # Shared slow trend with mutually unrelated jitter; levels are extremely close.
    ramp = np.arange(2000.0)
    left, right = ramp+rng.normal(size=len(ramp)), ramp+rng.normal(size=len(ramp))
    link, = _observe(left, right)["links"]
    assert link["metrics"]["r"] > .9999 and link["metrics"]["rmse_sd"] < .02
    assert link["kind"] == "association" and link["metrics"]["scale"] == "slow"


def test_slow_between_cycles_is_distinct_from_changes_within_cycles():
    rng = np.random.default_rng(15)
    seg = np.repeat(np.arange(40), 60)
    base = np.repeat(rng.normal(0, 12, 40), 60)
    x, y = base + rng.normal(size=len(seg)), base + rng.normal(size=len(seg))
    x[:18] = np.nan   # first group below 75% support
    link, = _observe(x, y, segments=seg)["links"]
    m = link["metrics"]
    assert (m["slow_groups"], m["slow_method"], m["scale"]) == (39, "segment", "slow")
    assert m["difference_pairs"] == 40*59-18
    assert abs(m["difference_r"]) < .2 < .99 < m["slow_r"]
    np.testing.assert_allclose(m["slow_r"], np.corrcoef(x[60:].reshape(39, 60).mean(1),
                                                       y[60:].reshape(39, 60).mean(1))[0, 1])


def test_scale_distinguishes_increment_only_and_level_only():
    rng = np.random.default_rng(5236)
    seg = np.repeat(np.arange(64), 8)
    noise = rng.normal(size=len(seg))
    x = noise + rng.normal(size=64)[seg]*100
    y = noise - rng.normal(size=64)[seg]*100
    increment, = _observe(x, y, segments=seg)["links"]
    assert increment["metrics"]["scale"] == "increment"
    assert increment["metrics"]["difference_r"] == pytest.approx(1)
    level, = _observe(x, x+5, segments=np.arange(len(seg)))["links"]
    assert level["metrics"]["difference_r"] is None
    assert level["metrics"]["scale"] == "level"


@pytest.mark.parametrize("invalid", [
    {"ids": ["x", "X"]}, {"ids": ["x", "bad/field"]}, {"units": ["kg", " "]},
    {"units": ["A", "\ud800"]}, {"units": ["A"]},
    {"values": np.full((100, 2), np.inf)}, {"values": np.full((100, 2), 2e12)},
    {"values": np.zeros((100, 2), complex)}, {"values": np.zeros((100, 2), bool)},
    {"values": np.zeros((100, 3))}, {"values": np.ma.masked_all((100, 2))},
    {"values": np.array(1)}, {"segments": np.arange(100)[::-1]},
    {"segments": np.zeros(99, int)}, {"segments": np.zeros(100, float)},
    {"segments": -np.ones(100, int)}, {"segments": np.full(100, 2**63, np.uint64)},
    {"train_end": 0}, {"train_end": True}, {"train_end": 101},
])
def test_invalid_observations(invalid):
    args = dict(ids=["x", "y"], units=["m", "m"], values=np.ones((100, 2)),
                segments=np.zeros(100, int), train_end=100)
    with pytest.raises(ValueError):
        discover(**{**args, **invalid})


def test_bounded_profiles_and_memory_limit():
    x = np.tile(np.arange(80)[:, None], 32)
    result = discover([f"c{i}" for i in range(32)], ["W"]*32, x, np.zeros(len(x), int), train_end=len(x))
    assert len(validate_observations(result)["links"]) == 496
    with pytest.raises(ValueError):
        discover([f"c{i}" for i in range(33)], ["W"]*33, x, np.zeros(len(x), int), train_end=len(x))
    with pytest.raises(ValueError):
        discover(["c"], ["W"], np.zeros((150001,1)), np.zeros(150001, int), train_end=150001)


@pytest.mark.parametrize("mutation", [
    lambda r: r.update(scope="RETROSPECTIVE"),
    lambda r: r.update(extra=None),
    lambda r: r.update(units=["K", "V"]),
    lambda r: r.update(train_sha256="unknown"),
    lambda r: r["links"].append(copy.deepcopy(r["links"][0])),
    lambda r: r["links"][0].update(kind="transfer"),
    lambda r: r["links"][0].update(kind="association"),
    lambda r: r["links"][0].update(left="B",right="A"),
    lambda r: r["links"][0].update(left="C"),
    lambda r: r["links"][0]["metrics"].update(scale="level"),
    lambda r: r["links"][0]["metrics"].update(pairs=1000),
    lambda r: r["links"][0]["metrics"].update(difference_pairs=0, difference_r=.999),
    lambda r: r["links"][0]["metrics"].update(r=.6),
    lambda r: r["links"][0]["metrics"].update(r=True),
])
def test_reject_inconsistent_snapshot_even_if_rehashed(mutation):
    x = np.arange(120, dtype=float)
    r = _observe(x, x)
    mutation(r)
    _rehash(r)
    with pytest.raises(ValueError):
        validate_observations(r)


def test_unsealed_mutation_and_nonfinite_value_rejected():
    x = np.arange(120, dtype=float)
    r = _observe(x, x)
    r["train_sha256"] = "f"*64
    with pytest.raises(ValueError, match="HASH"):
        validate_observations(r)
    r["links"][0]["metrics"]["r"] = float("nan")
    with pytest.raises(ValueError):
        validate_observations(r)
