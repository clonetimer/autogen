"""Exercise the guarded plan through the V9 CSV reader and window builder."""
from copy import deepcopy

import numpy as np
import pytest

from phm_design.discovery.clock import load_series
from phm_design.discovery.regression import windows
from phm_design.mechanism.bridge import cross_plan
from phm_design.mechanism.graph import verify


def _case(folder, order="abc"):
    ids = list(order)
    card = dict(
        schema="phm.autogen.mechanism.v1", id="rig", title="台架", context="合成数据", split="按时间",
        entities=[dict(id="plant", label="台架", kind="scope")],
        channels=[dict(id=k, label=k, unit="bar", hz=1, role="sensor", use="input") for k in sorted(ids)],
        evidence=[dict(id="design", kind="policy", source="synthetic", scope="PROPOSED", note="防止泄漏")],
        relations=[], exclude_fields=["timestamp"])
    config = dict(
        schema="phm.autogen.discovery.v1", origin="synthetic", clock="elapsed_seconds",
        clock_note="seconds", time_confirmed=True, title="台架", unit="bar", context="合成数据",
        label=None, sources=[dict(file="signals.csv", group="g", channels=ids)],
        channel_labels={k: k for k in ids}, group_labels={"g": "台架"})
    t = np.arange(400)
    a = np.sin(.11*t)
    cols = dict(a=a, b=a, c=1-2*a+.1*np.sin(.9*t), d=np.sin(2.31*t))
    _write(folder, np.column_stack([t] + [cols[k] for k in ids]))
    return card, config


def _write(folder, rows):
    np.savetxt(folder / "signals.csv", rows, delimiter=",", fmt=["%d"] + ["%.17g"]*(rows.shape[1]-1))


def test_alias_filtered_and_reranked_before_window_extraction(tmp_path):
    card, config = _case(tmp_path, "cab")
    report = cross_plan(card, tmp_path, config)
    plan = report["plan"]
    assert plan["ids"] == ["c", "a", "b"]
    assert report["original_count"] == report["accepted_count"] == 3
    assert not report["production_approved"] and not plan["automatic_deployment"]
    assert not plan["events"] and not plan["rejected_events"]
    assert all(t["kind"] == "cross" for t in plan["tasks"])
    assert report["decisions"][0]["state"] == "retained"
    decision = report["decisions"][1]
    assert decision["state"] == "filtered" and decision["reason_edges"]
    assert decision["original_peer"] == "b" and decision["removed"] == ["b"]
    task = plan["tasks"][1]
    assert task["channel"] == "a"
    assert task["inputs"] == ["c"] and task["peer"] == decision["peer"] == "c"
    assert task["minimum"] <= task["score"] == decision["score"] < decision["original_score"]
    t, x, s, _ = load_series(tmp_path, config["sources"], clock=config["clock"])
    features, targets, controls = windows((t, x, s), task, plan["ids"])
    np.testing.assert_array_equal(features, x[:, :1])
    np.testing.assert_array_equal(targets, x[:, 1:2])
    assert not controls
    x[:, 1:] += 1000
    new_features, _, _ = windows((t, x, s), task, plan["ids"])
    np.testing.assert_array_equal(features, new_features)


def test_changing_both_held_out_splits_keeps_every_digest(tmp_path):
    card, config = _case(tmp_path)
    original = deepcopy((card, config))
    report = cross_plan(card, tmp_path, config)
    verify(report, "phm.autogen.guarded-cross.v1")
    assert report["train_end"] == 240 and report["nominal_hz"] == 1
    rows = np.loadtxt(tmp_path / "signals.csv", delimiter=",")
    rows[240:, 0] *= 10
    rows[240:, 1:] = np.random.default_rng(2).normal(size=(160, 3))
    _write(tmp_path, rows)
    assert cross_plan(card, tmp_path, config) == report
    assert (card, config) == original
    rows[0, 1] += 5
    _write(tmp_path, rows)
    assert cross_plan(card, tmp_path, config)["observations_sha256"] != report["observations_sha256"]


def test_mask_removes_only_strong_peer_so_tasks_fail_gate(tmp_path):
    card, config = _case(tmp_path, "acd")
    card["relations"].append(dict(id="hide", kind="mask", inputs=["a"], outputs=["c"],
                                  evidence=["design"], condition="同刻", note="隔离测点"))
    report = cross_plan(card, tmp_path, config)
    assert report["original_count"] == 2 and not report["plan"]["tasks"]
    assert len(report["plan"]["rejected"]) == 3
    for item in report["decisions"]:
        assert item["state"] == "rejected" and item["reason"] == "INSUFFICIENT_ASSOCIATION_AFTER_MASK"
        assert item["reason_edges"] == ["hide"] and item["inputs"] == ["d"]
        assert item["score"] < item["minimum"] == .25


@pytest.mark.parametrize("extra,reason", [(False, "POLICY_NO_INPUTS"), (True, "NO_RECORDED_PEER")])
def test_no_fallback_to_alias_or_unrecorded_peer(tmp_path, extra, reason):
    card, config = _case(tmp_path, "ab")
    if extra:
        card["channels"].append(dict(card["channels"][0], id="unrecorded"))
    report = cross_plan(card, tmp_path, config)
    assert report["original_count"] == 2 and not report["accepted_count"]
    assert not report["plan"]["tasks"]
    assert all(d["reason"] == reason and not d["inputs"] for d in report["decisions"])


@pytest.mark.parametrize("use,reason", [("review", "POLICY_REVIEW"), ("exclude", "POLICY_EXCLUDED")])
def test_review_and_exclusion_apply_to_input_and_target(tmp_path, use, reason):
    card, config = _case(tmp_path, "ac")
    card["channels"][0]["use"] = use
    report = cross_plan(card, tmp_path, config)
    assert report["decisions"][0]["reason"] == reason
    assert not report["plan"]["tasks"]


@pytest.mark.parametrize("edit,code", [({"id": "x"}, "CROSS_CHANNEL"), ({"unit": "Pa"}, "CROSS_UNIT"),
                                       ({"hz": 2}, "CROSS_RATE")])
def test_channel_binding_fails_closed(tmp_path, edit, code):
    card, config = _case(tmp_path)
    card["channels"][-1].update(edit)
    with pytest.raises(ValueError, match=code):
        cross_plan(card, tmp_path, config)
