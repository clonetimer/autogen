"""Task gates, masking and chronology, using tiny synthetic fixtures."""
from copy import deepcopy
import json

import numpy as np
import pytest

from phm_design.discovery import describe, run, schema, view_payload
from phm_design.discovery.__main__ import main
from phm_design.discovery.design import MAX_FIT, compile_plan
from phm_design.discovery.events import fit_events
from phm_design.discovery.regression import _choose, compare, windows

IDS = ["a", "b", "idle"]
SOURCES = [dict(group="v", file="example.csv", channels=IDS)]


@pytest.fixture
def signals():
    t = np.arange(400, dtype=float)
    x = np.column_stack((t, -t, 1 + t*0))
    return t, x, (t >= 100).astype(int)


def _plan(block):
    t, x, s = block
    return compile_plan(describe(t, x, s, SOURCES), s, fit_events(x, s, IDS))


@pytest.mark.parametrize("kind,h", [("forecast", 1), ("forecast", 4), ("masked", 2), ("cross", 1)])
def test_visible_offsets_and_no_target_in_features_or_simple_controls(signals, kind, h):
    t, x, s = signals
    plan = _plan(signals)
    assert all(v["reason"] == "CONSTANT" for v in plan["rejected"])
    spec = next(r for r in plan["tasks"] if r["id"] == f"a/{kind}_{h}")
    feats, targets, controls = windows(signals, spec, IDS)
    start = targets[:, 0].astype(int) - spec["target_rows"][0]
    assert np.all(s[start] == s[start+spec["width"]-1])
    assert np.unique(targets).size == targets.size
    if kind == "forecast":
        assert feats[0, -3] == targets[0, 0] - h == 7
        assert controls["lag2"][0, 0] == 6
    if kind == "masked":
        assert targets[0].tolist() == [4., 5.]
        np.testing.assert_allclose(controls["linear_interpolation"], targets)
    if kind == "cross":
        np.testing.assert_array_equal(feats, x[:, 1:])
    polluted = x.copy()
    polluted[spec["target_rows"], :] += 1000
    if kind == "cross":
        polluted = x.copy()
        polluted[:, 0] += 1000
    fx, y, best = windows((t, polluted, s), spec, IDS)
    assert np.all(y[0] != targets[0])
    np.testing.assert_array_equal(fx[0], feats[0])
    for k in best:
        np.testing.assert_array_equal(best[k][0], controls[k][0])


def test_gates_reject_noise_and_retrospective_statistics(signals):
    t, _, s = signals
    x = np.random.default_rng(272).normal(size=(len(t), 3))
    assert not _plan((t, x, s))["tasks"]
    with pytest.raises(ValueError, match="TRAIN_ONLY"):
        compile_plan(describe(t, x, s, SOURCES, scope="FULL_DESCRIPTIVE"), s, fit_events(x, s, IDS))


def test_very_short_segments_cannot_form_temporal_context(signals):
    t, x, _ = signals
    plan = _plan((t, x, np.arange(len(t))))
    assert {v["kind"] for v in plan["tasks"]} == {"cross"}
    singletons = (t, x, np.arange(len(t)))
    temporal = _plan(signals)
    temporal["tasks"] = [r for r in temporal["tasks"] if r["kind"] != "cross"]
    validation = compare(singletons, temporal, {})
    assert {v["reason"] for v in validation["skipped"]} == {"SHORT_VALIDATION"}
    test = compare(singletons, temporal, {}, decisions={})
    assert {v["reason"] for v in test["skipped"]} == {"NO_VALIDATED_DECISION"}


def test_subsample_is_fit_only(signals):
    t = np.arange(9000)
    data = t, np.tile(t[:, None], (1, 3)), t*0
    spec = _plan(signals)["tasks"][0]
    x, y, _ = windows(data, spec, IDS, train=True)
    actual = windows(data, spec, IDS)[1]
    assert len(y) == len(x) == MAX_FIT < len(actual)
    np.testing.assert_array_equal(y[[0, -1]], actual[[0, -1]])


@pytest.mark.parametrize("baseline,trial,expected", [(0, 0, "lag2"), (1, .981, "lag2"), (1, .98, "ridge")])
def test_two_percent_validation_guard(baseline, trial, expected):
    assert _choose(dict(lag2=baseline, ridge=trial, mlp=trial, same_group=0)) == (expected, "lag2")


def test_constant_input_exports_rejections_and_cli_checks_integrity(tmp_path):
    cfg = dict(schema="phm.autogen.discovery.v1", origin="synthetic", unit="u",
               context="constant", title="demo", clock_note="seconds", clock="elapsed_seconds",
               sources=deepcopy(SOURCES), group_labels={"v": "demo"}, time_confirmed=True,
               channel_labels={k: k for k in IDS}, label=None)
    data = tmp_path / "example.csv"
    data.write_text("".join(f"{i},1,2,0\n" for i in range(400)), encoding="utf-8")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    config = ["--data", str(tmp_path), "--config", str(path)]
    out = tmp_path / "out"
    main(["schema", "--out", str(tmp_path / "schema.json")])
    assert json.loads((tmp_path / "schema.json").read_bytes()) == schema()
    main(["plan", *config, "--out", str(tmp_path / "plan")])
    assert not (tmp_path / "plan" / "models.json").exists()
    main(["run", *config, "--out", str(out)])
    assert not json.loads((out / "assessment.json").read_bytes())["results"]
    dest = tmp_path / "view.html"
    main(["view", "--data", str(tmp_path), "--run", str(out), "--out", str(dest)])
    assert "example.csv" in dest.read_text(encoding="utf-8")
    data.write_text(data.read_text().replace("1,2,0", "1,3,0"), encoding="utf-8")
    with pytest.raises(ValueError, match="CSV_CHANGED"):
        view_payload(tmp_path, out)
    with pytest.raises(ValueError, match="INPUT_MISMATCH"):
        run(tmp_path, cfg, tmp_path / "bad", replay=out)
    (out / "events.json").write_text("{}")
    with pytest.raises(ValueError, match="REPORT_CHANGED"):
        view_payload(tmp_path, out)
    with pytest.raises(SystemExit):
        main(["run", *config, "--out", str(out)])


def test_entity_ablation_uses_explicit_mapping_only():
    from phm_design.discovery.regression import _subsets

    groups = {"a": "m", "b": "n", "c": "n"}
    task = dict(channel="a", inputs=["b", "c"], kind="cross", peer="b")
    assert "same_entity" not in _subsets(task, list(groups), groups, None)
    mapping = {"a": "unit1", "b": "unit2", "c": "unit1"}
    subset = _subsets(task, list(groups), groups, mapping)
    assert subset["same_entity"] == [1] and subset["other_groups"] == [0, 1]


def test_changing_only_reference_does_not_rewrite_frozen_choice():
    from phm_design.discovery.regression import _choose

    # Equal projection is an extra comparison. Original selection remains inspectable.
    scores = dict(persistence=1., history_mean_grid=.8, ridge_grid=.9)
    assert _choose(scores) == ("ridge_grid", "persistence")
