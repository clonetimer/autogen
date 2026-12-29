"""A held-out comparison must not become a second strategy selection."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from phm_design.industrial import neural_fit
from phm_design.industrial.networks import structures
from phm_design.industrial.neural_audit import audit_controls
from phm_design.industrial_contracts import ContractRejected


TRIAL = dict(labels=["fault", "ok"], healthy_label="ok")
POLICY = dict(min_devices=1, min_recall=.8, max_false_alarm=.2, max_regression=0.)


def _x(level):
    return [[level]] * 4


@pytest.fixture(scope="module")
def controls():
    spec = structures(1, 4, families=["linear"], widths=[4], kernels=[3],
                      max_parameters=100, max_candidates=1)[0]
    x = [_x(n) for n in (-3, -2, 2, 3)]
    options = dict(seed=19, steps=40, learning_rate=.1)
    source = neural_fit.fit_network(spec, x, [0, 0, 1, 1], **options)
    target = [_x(n) for n in (-2.5, 2.5)]
    y = [1, 0]
    return {
        "source_only": source,
        "scratch": neural_fit.fit_network(spec, target, y, **options),
        "frozen": neural_fit.fit_network(spec, target, y, initial=source, freeze_encoder=True,
                                          **options),
        "finetune": neural_fit.fit_network(spec, target, y, initial=source, **options),
        "pooled": neural_fit.fit_network(spec, x + target, [0, 0, 1, 1] + y, **options),
    }


def _evidence():
    held, windows = [], {}
    for device, environment, direction in (("b", "fast", -1), ("a", "fast", -1),
                                            ("b", "rated", 1)):
        for label, x in (("ok", -1), ("fault", 1)):
            rid = f"{device}_{environment}_{label}"
            held.append(dict(record_id=rid, role="VALIDATION", physical_id=device,
                             environment_id=environment, label=label))
            windows[rid] = SimpleNamespace(values=_x(direction * x * (1 + .1 * len(held))))
    return held, windows


def test_raw_classifiers_including_source_on_unseen_mode(controls, monkeypatch):
    held, windows = _evidence()
    original = deepcopy(controls)
    monkeypatch.setattr(neural_fit, "fit_network", lambda *a, **kw: pytest.fail("refitted"))
    report = audit_controls(controls, "frozen", TRIAL, held, windows, {"fast"}, POLICY)
    assert controls == original
    assert report["passed"] and not report["production_approved"]
    assert report["selected_strategy"] == "frozen"
    assert set(report["controls"]) == set(controls)
    frozen = report["controls"]["frozen"]
    assert frozen["artifact_sha256"] == controls["frozen"]["artifact_sha256"]
    assert frozen["target"] == dict(tp=2, tn=2, fn=0, fp=0, faults=2, healthy=2, records=4,
                                     recall=1., false_alarm=0., balanced_accuracy=1.)
    assert frozen["other"]["balanced_accuracy"] == 0
    assert frozen["all"]["balanced_accuracy"] == 2 / 3
    assert report["comparisons"]["source_only"] == dict(
        recall_delta=1, false_alarm_delta=-1, balanced_accuracy_delta=1)
    assert report["comparisons"]["scratch"]["balanced_accuracy_delta"] == 0
    assert [(g["physical_id"], g["environment_id"]) for g in report["groups"]] == [
        ("a", "fast"), ("b", "fast"), ("b", "rated")]
    assert report["groups"][-1]["comparisons"] == {}
    json.dumps(report, allow_nan=False)


def test_worse_than_scratch_rejected_without_switching(controls):
    report = audit_controls(controls, "source_only", TRIAL, *_evidence(), {"fast"}, POLICY)
    assert not report["passed"] and report["selected_strategy"] == "source_only"
    assert "target/transfer/scratch/RECALL_REGRESSION" in report["reasons"]
    assert "target/transfer/scratch/FALSE_ALARM_REGRESSION" in report["reasons"]
    assert report["comparisons"]["scratch"]["balanced_accuracy_delta"] == -1


def test_per_device_harm_cannot_be_hidden_by_good_average(controls):
    held, windows = _evidence()
    for row in held:
        if row["physical_id"] == "a":
            row["label"] = "fault" if row["label"] == "ok" else "ok"
    report = audit_controls(controls, "finetune", TRIAL, held, windows, {"fast"}, POLICY)
    assert report["comparisons"]["source_only"]["balanced_accuracy_delta"] == 0
    assert not report["passed"]
    assert report["reasons"] == ["a/fast/transfer/source_only/RECALL_REGRESSION",
                                 "a/fast/transfer/source_only/FALSE_ALARM_REGRESSION"]


def test_exact_regression_boundary_is_permitted(controls, monkeypatch):
    # Recall 0.7 - 0.8 falls just below -0.1 under direct floating-point subtraction.
    def load(artifact):
        positives = 7 if artifact is controls["frozen"] else 8
        return lambda x: [int(0 < window[0][0] <= positives) for window in x]

    monkeypatch.setattr(neural_fit, "load_predictor", load)
    held = [dict(record_id=str(i), role="VALIDATION", physical_id="a", environment_id="fast",
                 label="fault" if i else "ok") for i in range(11)]
    windows = {str(i): SimpleNamespace(values=_x(i)) for i in range(11)}
    report = audit_controls(controls, "frozen", TRIAL, held, windows, {"fast"},
                            dict(POLICY, min_recall=.7, max_regression=.1))
    assert report["passed"] and report["comparisons"]["scratch"]["recall_delta"] == -.1
    assert not audit_controls(controls, "frozen", TRIAL, held, windows, {"fast"},
                              dict(POLICY, min_recall=.7, max_regression=.099))["passed"]


def test_shared_mode_is_a_target_and_empty_subsets_have_no_rates(controls):
    report = audit_controls(controls, "frozen", TRIAL, *_evidence(), {"rated", "fast"}, POLICY)
    assert "b/rated/transfer/source_only/RECALL_REGRESSION" in report["reasons"]
    for metrics in report["controls"].values():
        assert metrics["all"] == metrics["target"]
        assert metrics["other"]["records"] == 0
        assert metrics["other"]["balanced_accuracy"] is None
    report = audit_controls(controls, "frozen", TRIAL, *_evidence(), {"missing"}, POLICY)
    assert not report["passed"] and "missing/transfer/MISSING_TARGET_VALIDATION" in report["reasons"]
    assert report["comparisons"]["scratch"]["recall_delta"] is None
    json.dumps(report, allow_nan=False)


def test_one_class_invalidates_a_device_comparison(controls):
    held, windows = _evidence()
    for row in held:
        if row["physical_id"] == "a":
            row["label"] = "ok"
    report = audit_controls(controls, "finetune", TRIAL, held, windows, {"fast"}, POLICY)
    assert not report["passed"] and "a/fast/transfer/BOTH_LABELS_REQUIRED" in report["reasons"]
    assert report["groups"][0]["comparisons"]["source_only"]["recall_delta"] is None


@pytest.mark.parametrize("problem", ["role", "duplicate", "missing", "choice", "artifact"])
def test_invalid_evidence_or_control_fails_closed(controls, problem):
    held, windows = _evidence()
    controls = deepcopy(controls)
    selected = "finetune"
    if problem == "role":
        held[0]["role"] = "TRAIN"
    elif problem == "duplicate":
        held[1] = held[0]
    elif problem == "missing":
        del controls["source_only"]
    elif problem == "choice":
        selected = "pick_on_validation"
    else:
        controls["pooled"]["weight_sha256"] = "0" * 64
    with pytest.raises(ContractRejected):
        audit_controls(controls, selected, TRIAL, held, windows, {"fast"}, POLICY)
