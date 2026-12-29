"""Health-score selection must precede calibration and the update audit."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from phm_design.industrial import health_design
from phm_design.industrial_contracts import ContractRejected


def fleet(devices=4, environments=("rated",), normal=(-1., 1.), fault=0.):
    """Two healthy modes with faults between them, invisible to the peak score."""
    records, features = [], {}
    for i, env in enumerate(environments):
        for n in range(devices):
            for j, x in enumerate([*normal, fault]):
                rid = f"r{i}_{n}_{j}"
                records.append(dict(role="TRAIN", record_id=rid, environment_id=env,
                                    physical_id=f"asset_{n}",
                                    label="OK" if j < len(normal) else "FAIL"))
                features[rid] = {"pressure": i * 100 + x}
    return SimpleNamespace(
        _temporal=False,
        _train={"records": records, "split_protocol": {"mode": "physical_group"}},
        _trial={"healthy_label": "OK", "labels": ["OK", "FAIL"],
                "task_type": "classification", "validation_target": "unseen_physical_device"},
        _training_features=features, _policy={"scale_floor": {"pressure": 0.01}},
    )


def test_multimodal_health_uses_real_knn_and_has_verifiable_folds():
    monitor = fleet(environments=("rated", "idle"))
    original = deepcopy(monitor)
    report = health_design.select_health(monitor)
    assert monitor == original
    assert report == json.loads(json.dumps(report, allow_nan=False))
    assert report["status"] == "RANKED" and report["method"] == "knn"
    assert not report["independent_validation"] and report["scope"] == "TRAIN_ONLY"
    assert report["planned_fit_calls"] == report["actual_fit_calls"] == 16
    assert len(report["groups"]) == 8
    assert [x["worst_group_auc"] for x in report["candidates"]] == [1., 0.]
    for group in report["groups"]:
        assert (group["fit_devices"], group["fit_healthy"]) == (3, 6)
        assert (group["held_healthy"], group["held_faults"]) == (2, 1)
        assert group["scores"]["knn"] == dict(wins=2, ties=0, pairs=2, auc=1.)
    monitor._train["records"].reverse()
    reordered = health_design.select_health(monitor)
    assert reordered["groups"] == report["groups"]
    assert reordered["candidates"] == report["candidates"]


@pytest.mark.parametrize(("fault", "auc", "ties"), [(1., .5, 2), (4., 1., 0)])
def test_auc_counts_half_ties_and_prefers_peak_on_equal_performance(fault, auc, ties):
    report = health_design.select_health(fleet(fault=fault))
    assert report["status"] == "RANKED" and report["method"] == "peak_z"
    assert [x["macro_auc"] for x in report["candidates"]] == [auc, auc]
    assert all(s["ties"] == ties for g in report["groups"] for s in g["scores"].values())


def test_fit_sees_only_healthy_peers_in_same_condition(monkeypatch):
    monitor = fleet(environments=("a", "b"))
    for i, row in enumerate(monitor._training_features.values()):
        row["pressure"] = i
    real = health_design.fit_scorer
    visits = []

    def spy(rows, floor, method):
        score = real(rows, floor, method)

        def predict(held):
            first = held[0]["pressure"]
            offset = first // 12 * 12
            expected = {i for i in range(offset, offset + 12)
                        if i % 3 != 2 and i // 3 != first // 3}
            assert len(rows) == len(expected) == 6
            assert {r["pressure"] for r in rows} == expected
            visits.append((first, method))
            return score(held)
        return predict

    monkeypatch.setattr(health_design, "fit_scorer", spy)
    report = health_design.select_health(monitor)
    assert len(set(visits)) == len(visits) == report["actual_fit_calls"] == 16


@pytest.mark.parametrize(("knn", "winner"), [
    ((0, 1, 1, 1), "peak_z"),  # Better macro, worse minimum.
    ((.5, 1, 1, 1), "knn"),    # Same minimum, better macro.
])
def test_worst_group_takes_priority_then_macro(monkeypatch, knn, winner):
    targets = {"peak_z": iter([.5] * 4), "knn": iter(knn)}

    def fake(rows, floors, method):
        return lambda query: [1., 1., 2 * next(targets[method])]

    monkeypatch.setattr(health_design, "fit_scorer", fake)
    assert health_design.select_health(fleet())["method"] == winner


@pytest.mark.parametrize("monitor", [
    fleet(devices=2), fleet(devices=3, normal=(1.,)), fleet(devices=33),
])
def test_preflight_skips_all_work_for_missing_peers_or_excess_cost(monitor, monkeypatch):
    monkeypatch.setattr(health_design, "fit_scorer", lambda *a: pytest.fail("unexpected fit"))
    report = health_design.select_health(monitor)
    assert report["method"] == "peak_z" and report["status"] == "PRESET"
    assert report["actual_fit_calls"] == 0 and report["candidates"] == []
    if report["planned_fit_calls"] > report["fit_limit"]:
        assert report["reason"] == "HEALTH_DESIGN_FIT_LIMIT"
    else:
        assert all(g["reason"] == "INSUFFICIENT_HEALTHY_PEERS" for g in report["groups"])


def test_one_missing_class_blocks_cherry_picking_complete_folds():
    monitor = fleet(environments=("rated", "idle"))
    monitor._train["records"][-1]["label"] = "OK"
    report = health_design.select_health(monitor)
    assert report["reason"] == "INCOMPLETE_FOLD_COVERAGE"
    assert [g["reason"] for g in report["groups"] if g["reason"]] == ["HELD_GROUP_MISSING_CLASS"]
    assert report["actual_fit_calls"] == 0


@pytest.mark.parametrize("setting", ["temporal", "unseen_environment", "healthy_only"])
def test_no_ranking_for_ineligible_studies(setting):
    monitor = fleet()
    del monitor._training_features
    if setting == "temporal":
        monitor._temporal = True
        monitor._train["split_protocol"]["mode"] = "temporal_forward"
    elif setting == "healthy_only":
        monitor._trial["task_type"] = "anomaly_detection"
        for r in monitor._train["records"]:
            r["label"] = "OK"
    else:
        monitor._trial["validation_target"] = "unseen_environment"
    report = health_design.select_health(monitor)
    assert report["status"] == "PRESET" and report["method"] == "peak_z"
    assert report["reason"] and not report["candidates"] and not report["groups"]
    assert report["actual_fit_calls"] == report["planned_fit_calls"] == 0


def test_protected_records_or_foreign_features_rejected():
    monitor = fleet()
    monitor._training_features["extra"] = {"pressure": 1.}
    with pytest.raises(ContractRejected, match="FEATURE_IDS"):
        health_design.select_health(monitor)
    monitor._train["records"][0]["role"] = "VALIDATION"
    with pytest.raises(ContractRejected, match="TRAIN_ONLY"):
        health_design.select_health(monitor)


@pytest.mark.parametrize("values", [[0.], [0., 1., float("nan")], [0., 1., -1.]])
def test_invalid_provider_result_aborts(monkeypatch, values):
    monkeypatch.setattr(health_design, "fit_scorer", lambda *a: lambda q: values)
    with pytest.raises(ContractRejected, match="INVALID_SCORES"):
        health_design.select_health(fleet())
