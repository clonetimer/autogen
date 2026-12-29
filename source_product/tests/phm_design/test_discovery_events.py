"""Synthetic tests for held-out prediction of next-sample changes."""
import json

import numpy as np
import pytest

from phm_design.discovery.events import fit_events, score_events, select_events


def _wave(n, offset=0):
    return ((np.arange(n) + offset) // 4 % 2)[:, None], np.zeros(n, dtype=int)


def _locked():
    models = fit_events(*_wave(804), ["a"])
    return models, select_events(models, *_wave(204, 2))


def test_train_eligibility_uses_exact_changes_and_inclusive_thresholds():
    i = np.arange(101)
    data = np.column_stack([
        (i % 5 < 2) * 1e-12, i // 4 % 16, i // 4 % 17, i // 2 % 2,
        i // 6 % 2, i * 0, i // 5 % 2,
    ])
    m = fit_events(data, i*0, list("abcdefg"))
    assert m["channels"] == ["a", "b", "g"]
    assert m["profiles"][0] == dict(channel="a", changes=40, unchanged=60,
                                    repeat_fraction=0.6, unique=2)
    assert m["profiles"][-1]["changes"] == 20
    assert {s["channel"]: s["reason"] for s in m["skipped"]} == {
        "c": "LEVEL_COUNT", "d": "LOW_REPETITION", "e": "PAIR_SUPPORT", "f": "LEVEL_COUNT",
    }
    assert not m["labels_used"]


def test_no_cross_gap_adjacencies_or_contexts_in_any_partition():
    # Each segment contributes one target. Half its final samples change.
    x = np.tile([0, 1, 1, 1, 1, 0, 1, 1, 1, 0], 32)[:, None]
    segments = np.arange(len(x)) // 5
    models = fit_events(x, segments, ["a"])
    assert models["profiles"][0]["changes"] == 96
    table = models["models"]["a"]
    # State is level 1, flags [1,0,0]. The target is excluded from the flags.
    assert table == dict(levels=[1.0], base_rate=0.5, counts=[[0, 0, 0, 0, 64, 0, 0, 0]],
                         changes=[[0, 0, 0, 0, 32, 0, 0, 0]])
    decisions = select_events(models, x, segments + 64)
    test = score_events(models, decisions, x, segments + 128)["results"][0]
    assert models["records"] == decisions["records"] == test["records"] == 64
    assert test["selected"] == "base_rate" and test["changes"] == 32
    assert test["gain"] == 0


def test_frozen_history_score_and_chronological_blocks():
    models, decisions = _locked()
    assert decisions["decisions"]["a"]["selected"] == "by_history"
    x, seg = _wave(205, 3)
    report = score_events(models, decisions, x, seg)
    result = report["results"][0]
    assert result["records"] == len(x) - 4
    assert result["selected"] == "by_history" and result["gain"] > 0.95
    y = x[4:, 0] != x[3:-1, 0]
    assert result["baseline_brier"] == pytest.approx(np.mean((y-0.25)**2))
    assert result["gain"] == pytest.approx(1-result["model_brier"]/result["baseline_brier"])
    for block, part in zip(result["blocks"], np.array_split(y, 4), strict=True):
        assert block["records"] == len(part) and block["changes"] == part.sum()
    assert not report["production_approved"]
    for artifact in (models, decisions, report):
        assert artifact == json.loads(json.dumps(artifact, allow_nan=False))


def test_test_reversal_preserves_negative_gain_and_missing_outcome():
    models, decisions = _locked()
    flat = np.zeros(104, int)
    result = score_events(models, decisions, flat[:, None], flat)["results"][0]
    assert result["selected"] == "by_history" and result["gain"] < 0
    assert result["brier_on_changes"] is None
    assert result["brier_on_unchanged"] == result["model_brier"]
    # In training, 100/400 level-0 targets change, all in the all-repeat cell.
    assert result["mean_probability"] == pytest.approx((100 + 8*0.25)/(100 + 8))


def test_unseen_levels_back_off_without_refitting_and_tie_prefers_baseline():
    models, decisions = _locked()
    x, seg = _wave(104)
    shifted = x * 4 - 2
    result = score_events(models, decisions, shifted, seg)["results"][0]
    assert result["unseen_levels"] == 100 and result["gain"] == 0
    assert result["mean_probability"] == models["models"]["a"]["base_rate"]
    assert select_events(models, shifted, seg)["decisions"]["a"]["selected"] == "base_rate"


def test_insufficient_or_single_class_support_is_explicit():
    def reason(stage):
        return stage["skipped"][0]["reason"]

    models, decisions = _locked()
    assert reason(fit_events(*_wave(104), ["a"], min_rows=101)) == "SHORT_TRAIN"
    x = np.tile([0, 1, 1, 1, 1], 64)[:, None]
    assert reason(fit_events(x, np.arange(len(x)) // 5, ["a"])) == "SINGLE_CLASS_TRAIN"
    assert reason(select_events(models, *_wave(67))) == "SHORT_VALIDATION"
    assert reason(score_events(models, decisions, *_wave(67))) == "SHORT_TEST"
    empty = fit_events(*_wave(0), ["a"])
    assert empty["channels"] == [] and empty["profiles"][0]["repeat_fraction"] is None
    validation = select_events(empty, *_wave(100))
    assert score_events(empty, validation, *_wave(100))["results"] == []


def test_changed_or_unrelated_snapshots_rejected():
    models, decisions = _locked()
    other = fit_events(*_wave(800), ["a"])
    with pytest.raises(ValueError, match="SELECTION_MISMATCH"):
        score_events(other, decisions, *_wave(100))
    decisions["decisions"]["a"]["selected"] = "by_level"
    with pytest.raises(ValueError, match="SNAPSHOT_CHANGED"):
        score_events(models, decisions, *_wave(100))
    models["models"]["a"]["counts"][0][0] += 1
    with pytest.raises(ValueError, match="SNAPSHOT_CHANGED"):
        select_events(models, *_wave(100))


def test_invalid_matrix_segment_order_and_configuration():
    with pytest.raises(ValueError, match="VALUES"):
        fit_events([[np.inf]], [0], ["a"])
    with pytest.raises(ValueError, match="SEGMENTS"):
        fit_events([[0], [0], [0]], [0, 1, 0], ["a"])
    with pytest.raises(ValueError, match="CHANNEL_IDS"):
        fit_events([[1, 2]], [0], ["a", "A"])
    with pytest.raises(ValueError, match="MIN_ROWS"):
        fit_events(*_wave(100), ["a"], min_rows=True)
