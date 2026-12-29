"""TRAIN-only device folds, model ranking, budgets and replay of waveform search."""
from copy import deepcopy
import json

import pytest

pytest.importorskip("torch")

from phm_design.industrial import neural_search as search
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.contracts import _fingerprint


TRIAL = {
    "task_type": "classification", "validation_target": "unseen_physical_device",
    "input_channels": ["x"], "labels": ["FAULT", "HEALTHY"], "healthy_label": "HEALTHY",
    "candidate_families": ["linear", "cnn1d", "tcn", "gru"],
    "budget": {"max_trials": 5, "max_fit_seconds": 120, "max_memory_mb": 256, "seed": 0},
}
CONFIG = {
    "widths": [3, 5], "kernels": [3, 5], "max_parameters": 4096, "max_candidates": 6,
    "steps": 2, "transfer_steps": 1, "learning_rate": 0.03,
}


def _data(n=3, samples=8):
    rows, values = [], {}
    for i in range(n):
        for label, sign in [("HEALTHY", -1), ("FAULT", 1)]:
            key = f"r{len(rows)}"
            rows.append({"role": "TRAIN", "record_id": key, "physical_id": f"d{i}",
                         "label": label, "source_sha256": _fingerprint(key)})
            values[key] = [[10 * i + sign * (t + 1) / samples] for t in range(samples)]
    return rows, values


def test_grouped_search_replays_winner_fits_scalers_inside_each_fold(monkeypatch):
    rows, values = _data()
    fit, centers = search.fit_network, []

    def tracked(spec, x, y, **options):
        assert y == [0, 1] * (len(y) // 2)
        artifact = fit(spec, x, y, **options)
        centers.append(artifact["center"][0])
        return artifact

    monkeypatch.setattr(search, "fit_network", tracked)
    artifact, study = search.search_network(rows, values, TRIAL, CONFIG)
    assert study["devices"] == ["d0", "d1", "d2"]
    assert study["selection_scope"] == "TRAIN" and study["independent_validation_required"]
    assert study["actual_fit_calls"] == len(centers) == 16
    assert centers == pytest.approx([15, 10, 5] * 5 + [10])
    assert study["max_candidates"] == 5
    assert [c["spec"]["family"] for c in study["candidates"]] == [
        "linear", "cnn1d", "tcn", "gru", "cnn1d"]
    for c in study["candidates"]:
        assert [f["physical_id"] for f in c["folds"]] == study["devices"]
        assert c["refit_tensor_bytes_estimate"] > 0
        assert all(f["tp"] + f["fn"] == f["tn"] + f["fp"] == 1 for f in c["folds"])
    assert artifact["spec"] == study["selected_spec"]
    assert artifact["class_counts"] == [3, 3]
    assert artifact["artifact_sha256"] == study["selected_artifact_sha256"]
    digest = _fingerprint({k: v for k, v in study.items() if k != "selection_sha256"})
    assert digest == study["selection_sha256"]
    assert json.loads(json.dumps(study, allow_nan=False)) == study
    repeated = search.search_network(rows, dict(reversed(values.items())), TRIAL, CONFIG)
    assert repeated == (artifact, study)


def test_worst_device_endpoint_precedes_macro_then_capacity_and_stable_id():
    small = search.fold_metrics("a", [1, 0], [0, 0])
    large = search.fold_metrics("b", [0, 1] * 10, [0, 1] * 10)
    assert small == {"physical_id": "a", "tp": 0, "tn": 1, "fp": 0, "fn": 1,
                     "recall": 0, "specificity": 1, "balanced_accuracy": 0.5}
    assert search.summarize_folds([small, large]) == {
        "worst_endpoint": 0, "macro_balanced_accuracy": 0.75}
    with pytest.raises(ContractRejected, match="BINARY_FOLD"):
        search.fold_metrics("a", [0], [0])

    def key(worst, macro, size=9, name="A"):
        return search._rank({"worst_endpoint": worst, "macro_balanced_accuracy": macro,
                             "spec": {"parameters": size, "id": name}})

    assert key(0.5, 0.6) < key(0.4, 0.9)
    assert key(0.5, 0.7) < key(0.5, 0.6, 8)
    assert key(0.5, 0.7, 8, "Z") < key(0.5, 0.7)
    assert key(0.5, 0.7) < key(0.5, 0.7, 9, "B")


def test_fit_limit_reserves_one_final_refit(monkeypatch):
    monkeypatch.setattr(search, "MAX_FITS", 7)
    _, study = search.search_network(*_data(), TRIAL, CONFIG)
    assert len(study["candidates"]) == 2
    assert study["actual_fit_calls"] == study["hard_fit_limit"] == 7
    _, study = search.search_network(*_data(), TRIAL, {**CONFIG, "max_candidates": 1})
    assert len(study["candidates"]) == 1
    assert study["actual_fit_calls"] == 4


@pytest.mark.parametrize("bad, reason", [
    ("CALIBRATION", "TRAIN_ONLY"), ("VALIDATION", "TRAIN_ONLY"), ("FINAL", "TRAIN_ONLY"),
    ("unknown_label", "NEURAL_LABEL"), ("extra_window", "RECORD_BINDING"),
    ("reuse", "DUPLICATE_SOURCE"), ("one_class", "BOTH_CLASSES_PER_DEVICE"),
    ("one_group", "INSUFFICIENT_DEVICES"), ("over_budget", "NO_REFIT_BUDGET"),
    ("channels", "WINDOW_VALUES"), ("nan", "WINDOW_VALUES"),
    ("temporal", "PHYSICAL_GROUP_REQUIRED"), ("family", "NETWORK_FAMILIES"),
    ("parameter_limit", "NO_FEASIBLE_STRUCTURE"), ("memory_limit", "MEMORY_ESTIMATE"),
])
def test_invalid_inputs_rejected_before_first_fit(monkeypatch, bad, reason):
    def no_fit(*args, **kwargs):
        pytest.fail("preflight should reject the whole study before training")

    monkeypatch.setattr(search, "fit_network", no_fit)
    trial, config = deepcopy(TRIAL), deepcopy(CONFIG)
    rows, values = _data()
    if bad in ("CALIBRATION", "VALIDATION", "FINAL"):
        rows[-1]["role"] = bad
    elif bad == "unknown_label":
        rows[0]["label"] = "OTHER"
    elif bad == "extra_window":
        values["extra"] = values["r1"]
    elif bad == "reuse":
        rows[-1]["source_sha256"] = rows[0]["source_sha256"]
    elif bad == "one_class":
        rows[-1]["label"] = "HEALTHY"
    elif bad == "one_group":
        rows, values = _data(1)
    elif bad == "over_budget":
        rows, values = _data(64)
    elif bad == "channels":
        values["r0"][0].append(1.5)
    elif bad == "nan":
        values["r1"][0][0] = float("nan")
    elif bad == "temporal":
        trial["validation_target"] = "future_same_device"
    elif bad == "family":
        trial["candidate_families"].append("tree")
    elif bad == "parameter_limit":
        config["max_parameters"] = 2
    elif bad == "memory_limit":
        # First (linear) model fits, later convolutional working set does not.
        rows, values = _data(3, 512)
        trial["budget"]["max_memory_mb"] = 1
    with pytest.raises(ContractRejected, match=reason):
        search.search_network(rows, values, trial, config)


def test_posthoc_time_limit_prevents_publishing_result(monkeypatch):
    monkeypatch.setattr(search, "perf_counter", iter([0, 121]).__next__)
    with pytest.raises(ContractRejected, match="POSTHOC_FIT_SECONDS_EXCEEDED"):
        search.search_network(*_data(), TRIAL, CONFIG)


def test_mathematical_ties_do_not_depend_on_device_order_or_roundoff():
    def score(counts):
        return search.summarize_folds([
            search.fold_metrics(str(i), [0] + [1] * 6, [0] + [1] * n + [0] * (6 - n))
            for i, n in enumerate(counts)])
    assert score([1, 2, 2]) == score([1, 1, 3]) == {
        "worst_endpoint": 1 / 6, "macro_balanced_accuracy": 23 / 36}
