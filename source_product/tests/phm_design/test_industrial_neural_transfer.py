"""Few-shot transfer, cold starts, physical-device isolation and budget checks."""
from copy import deepcopy
import json

import pytest

pytest.importorskip("torch")

from phm_design.industrial import neural_transfer as transfer
from phm_design.industrial.networks import structures
from phm_design.industrial.neural_fit import fit_network
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.contracts import _fingerprint


TRIAL = {
    "task_type": "classification", "validation_target": "unseen_physical_device",
    "input_channels": ["x"], "labels": ["FAULT", "HEALTHY"], "healthy_label": "HEALTHY",
    "candidate_families": ["linear", "cnn1d"],
    "budget": {"seed": 2, "max_trials": 6, "max_memory_mb": 256, "max_fit_seconds": 120},
}
CONFIG = {"widths": [4], "kernels": [3], "steps": 4, "transfer_steps": 2,
          "max_candidates": 6, "max_parameters": 4096, "learning_rate": 0.05}


def dataset(n=3):
    rows, values = [], {}
    for device in range(n + 1):
        for label, sign in [("HEALTHY", -1), ("FAULT", 1)]:
            key = f"r{len(rows)}"
            rows.append({"role": "TRAIN", "physical_id": f"d{device}",
                         "label": label, "record_id": key})
            values[key] = [[sign * (device + 1 + t * 0.01)] for t in range(8)]
    return rows, values


def fit_source(family="cnn1d"):
    _, values = dataset(0)
    spec = structures(1, 8, families=[family], widths=[4], kernels=[3],
                      max_parameters=4096, max_candidates=1)[0]
    return fit_network(spec, list(values.values()), [0, 1], seed=2, steps=4, learning_rate=0.05)


@pytest.fixture(scope="module")
def parent():
    return fit_source()


def test_all_controls_reproducible_no_device_overlap_or_parent_mutation(parent, monkeypatch):
    original = deepcopy(parent)
    rows, values = dataset()
    fit = transfer.timed_fit
    trace = []

    def track(spec, windows, *args, **kwargs):
        trace.append({round(abs(window[0][0])) - 1 for window in windows})
        return fit(spec, windows, *args, **kwargs)

    monkeypatch.setattr(transfer, "timed_fit", track)
    result = transfer.transfer_network(rows, values, TRIAL, CONFIG, parent=parent,
                                       new_devices=["d3", "d1", "d2"])
    artifact, report, controls = result
    assert report["actual_fit_calls"] == len(trace) == 16
    for i, held in enumerate([1, 2, 3, None]):
        current = {1, 2, 3} - {held}
        batch = trace[4 * i:4 * i + 4]
        assert batch.count(current) == 3 and batch.count(current | {0}) == 1

    assert report["selection_method"] == "LEAVE_ONE_NEW_DEVICE_OUT"
    assert report["new_devices"] == ["d1", "d2", "d3"]
    assert report["target_windows"] == 6 and report["source_windows"] == 2
    assert report["parent_artifact_sha256"] == parent["artifact_sha256"]
    assert report["learned_encoder"] and report["selection_scope"] == "TRAIN"
    assert report["selected_spec"] == parent["spec"]
    assert controls.keys() == {"source_only", "frozen", "finetune", "scratch", "pooled"}
    assert controls[report["selected_strategy"]] == artifact
    assert artifact["artifact_sha256"] == report["selected_artifact_sha256"]
    assert controls["source_only"] == original == parent
    assert controls["frozen"]["encoder_sha256"] == parent["encoder_sha256"]
    assert controls["frozen"]["trainable_parameters"] < parent["trainable_parameters"]
    for method in ("frozen", "scratch", "finetune"):
        assert controls[method]["steps"] == CONFIG["transfer_steps"]
        assert controls[method]["class_counts"] == [3, 3]
    for method in ("frozen", "finetune"):
        assert controls[method]["parent_weight_sha256"] == parent["weight_sha256"]
    assert controls["scratch"]["parent_weight_sha256"] is None
    assert controls["pooled"]["parent_weight_sha256"] is None
    assert controls["pooled"]["steps"] == CONFIG["steps"]
    assert controls["pooled"]["class_counts"] == [4, 4]
    for candidate in report["candidates"]:
        assert candidate["artifact_sha256"] == controls[candidate["strategy"]]["artifact_sha256"]
        assert [f["physical_id"] for f in candidate["folds"]] == report["new_devices"]
    json.dumps(result, allow_nan=False)
    assert report["selection_sha256"] == _fingerprint(
        {k: v for k, v in report.items() if k != "selection_sha256"})
    assert result == transfer.transfer_network(rows, values, TRIAL, CONFIG, parent=parent,
                                               new_devices=["d1", "d2", "d3"])


@pytest.mark.parametrize("best", ["scratch", "source_only", "pooled", "finetune", "tie"])
def test_strategy_can_decline_transfer_and_ties_are_prespecified(parent, monkeypatch, best):
    def outcomes(artifact, _):
        if artifact["artifact_sha256"] == parent["artifact_sha256"]:
            key = "source_only"
        elif artifact["parent_weight_sha256"] is not None:
            key = "frozen" if artifact["freeze_encoder"] else "finetune"
        else:
            key = "pooled" if artifact["steps"] == CONFIG["steps"] else "scratch"
        return [0, 1] if best in (key, "tie") else [1, 0]

    monkeypatch.setattr(transfer, "predict_network", outcomes)
    _, report, _ = transfer.transfer_network(*dataset(2), TRIAL, CONFIG, parent=parent,
                                             new_devices=["d1", "d2"])
    assert report["selected_strategy"] == ("frozen" if best == "tie" else best)


def test_one_device_has_no_ranked_results_and_linear_has_no_learned_encoder(monkeypatch):
    monkeypatch.setattr(transfer, "predict_network", lambda *_: pytest.fail("unexpected ranking"))
    _, report, controls = transfer.transfer_network(*dataset(1), TRIAL, CONFIG,
                                                    parent=fit_source("linear"), new_devices=["d1"])
    assert report["selection_method"] == "PRESET_SINGLE_DEVICE_NO_RANKING"
    assert report["independent_validation_required"] and not report["learned_encoder"]
    assert report["actual_fit_calls"] == 4 and report["selected_strategy"] == "frozen"
    assert controls["frozen"]["weights"] == controls["finetune"]["weights"]
    assert all(not c["folds"] and c["macro_balanced_accuracy"] is None
               and c["worst_endpoint"] is None for c in report["candidates"])


@pytest.mark.parametrize("devices", [[], None, "d1", ["d1", "d1"], ["d9"], ["d1", "d0"]])
def test_invalid_or_missing_partition_fails_closed(parent, devices):
    with pytest.raises(ContractRejected, match="TRANSFER_"):
        transfer.transfer_network(*dataset(1), TRIAL, CONFIG, parent=parent, new_devices=devices)


@pytest.mark.parametrize("case", ["budget", "held", "single_class", "window", "parent", "limit"])
def test_errors_precede_any_transfer_fit(parent, monkeypatch, case):
    monkeypatch.setattr(transfer, "timed_fit", lambda *a, **k: pytest.fail("unexpected fit"))
    n = 16 if case == "budget" else 2
    rows, values = dataset(n)
    source, config = deepcopy(parent), dict(CONFIG)
    if case == "held":
        rows[-1]["role"] = "VALIDATION"
    elif case == "single_class":
        rows[-1]["label"] = "HEALTHY"
    elif case == "window":
        values = {k: v[:-1] for k, v in values.items()}
    elif case == "parent":
        source["center"][0] += 1
    elif case == "limit":
        config["max_parameters"] = 1
    with pytest.raises(ContractRejected):
        transfer.transfer_network(rows, values, TRIAL, config, parent=source,
                                  new_devices=[f"d{i}" for i in range(1, n + 1)])
