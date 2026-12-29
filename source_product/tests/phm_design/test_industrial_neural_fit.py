"""Synthetic window tests for training, artifact integrity and parameter transfer."""
from copy import deepcopy
import json

import pytest

torch = pytest.importorskip("torch")

from phm_design.industrial import neural_fit
from phm_design.industrial.networks import structures
from phm_design.industrial.neural_fit import fit_network, load_predictor, predict_network
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.contracts import _fingerprint


def specification(family="linear"):
    return structures(2, 8, families=[family], widths=[8], kernels=[3],
                      max_parameters=5000, max_candidates=1)[0]


def windows(levels):
    return [[[1e9 + level, 42.0] for _ in range(8)] for level in levels]


X, Y = windows([-3, -1, 1, 3]), [0, 0, 1, 1]
OPTIONS = {"seed": 19, "steps": 25, "learning_rate": 0.05}


@pytest.fixture(scope="module")
def source():
    return fit_network(specification(), X, Y, **OPTIONS)


@pytest.mark.parametrize("family", ["linear", "cnn1d", "tcn", "gru"])
def test_reproducible_cpu_fit_and_json_round_trip(family):
    spec = specification(family)
    state, threads = torch.get_rng_state(), torch.get_num_threads()
    fitted = fit_network(spec, X, Y, **OPTIONS)
    assert fit_network(spec, X, Y, **OPTIONS) == fitted
    assert fitted["parent_weight_sha256"] is None
    assert fitted["trainable_parameters"] == spec["parameters"]
    assert fitted["class_counts"] == [2, 2]
    assert fitted["weight_sha256"] == _fingerprint(fitted["weights"])
    assert fitted["center"] == pytest.approx([1e9, 42.0], rel=0, abs=1e-6)
    assert fitted["scale"] == pytest.approx([5**0.5, 1e-6])
    decoded = json.loads(json.dumps(fitted, allow_nan=False))
    assert predict_network(decoded, X) == Y
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.get_num_threads() == threads


def test_loaded_predictor_is_independent_of_batch_composition_and_caller(source, monkeypatch):
    snapshot = deepcopy(source)
    predict = load_predictor(snapshot)
    monkeypatch.setattr(neural_fit, "restore_network", lambda *_: pytest.fail("reloaded model"))
    snapshot["center"][0] = 0.0
    snapshot["weights"].clear()
    snapshot["spec"]["samples"] = 0
    assert predict(windows([-2])) == [0]
    assert predict(windows([2])) == [1]
    assert predict(windows([-2, 2, -1000])) == [0, 1, 0]


def test_recurrent_classifier_learns_order_with_identical_mean_and_variance():
    def ramp(slope):
        return [[(i - 3.5) * slope, 42.0] for i in range(8)]

    train = [ramp(s) for s in (-2, -1, 1, 2)]
    fitted = fit_network(specification("gru"), train, Y, **OPTIONS)
    assert predict_network(fitted, [ramp(-1.5), ramp(1.5)]) == [0, 1]


def test_large_hidden_state_rejects_full_batch_fit_but_splits_inference(monkeypatch):
    spec = specification("cnn1d")
    monkeypatch.setattr(neural_fit, "_MAX_HIDDEN_VALUES", len(X) * spec["samples"] * spec["width"])
    fitted = fit_network(spec, X, Y, **OPTIONS)
    with pytest.raises(ContractRejected, match="HIDDEN_BUDGET"):
        fit_network(spec, X + X, Y + Y, **OPTIONS)
    assert predict_network(fitted, X + X[:1]) == Y + Y[:1]


def test_head_transfer_and_full_fine_tune_preserve_parent_and_scaler():
    spec = specification("gru")
    parent = fit_network(spec, X, Y, **OPTIONS)
    before = deepcopy(parent)
    target, labels = windows([-2.5, -1.5, 2.5, 3.5]), [1, 1, 0, 0]
    options = dict(OPTIONS, initial=parent, steps=50)
    frozen = fit_network(spec, target, labels, freeze_encoder=True, **options)
    tuned = fit_network(spec, target, labels, **options)
    assert parent == before
    assert frozen["encoder_sha256"] == parent["encoder_sha256"] != tuned["encoder_sha256"]
    assert frozen["trainable_parameters"] < tuned["trainable_parameters"] == spec["parameters"]
    for child in (frozen, tuned):
        assert child["parent_weight_sha256"] == parent["weight_sha256"] != child["weight_sha256"]
        assert child["center"] == parent["center"]
        assert child["scale"] == parent["scale"]
        assert predict_network(child, target) == labels
    frozen["spec"].clear()
    tuned["center"].clear()
    assert parent == before and spec == before["spec"]


def test_balanced_loss_ignores_duplicate_samples_within_one_class(source):
    options = dict(OPTIONS, initial=source, freeze_encoder=True, steps=4)
    a = fit_network(source["spec"], windows([-3, 1]), [1, 0], **options)
    b = fit_network(source["spec"], windows([-3, 1, 1, 1]), [1, 0, 0, 0], **options)
    assert b["class_counts"] == [3, 1]
    for key in a["weights"]:
        torch.testing.assert_close(torch.tensor(a["weights"][key]), torch.tensor(b["weights"][key]))


@pytest.mark.parametrize("bad", [
    [], [X[0][:-1]], [[[1]] * 8], windows([float("nan")]), windows([float("inf")]),
    [[[True, 1]] * 8], [[["3", 1]] * 8], [[[10**1000, 1]] * 8],
])
def test_strict_window_contract(source, bad):
    with pytest.raises(ContractRejected):
        predict_network(source, bad)


@pytest.mark.parametrize("labels", [[1] * 4, [0] * 4, [False, 0, 1, 1], [2, 0, 1, 1], [1]])
def test_source_and_target_both_require_binary_supervision(source, labels):
    for parent in (None, source):
        with pytest.raises(ContractRejected):
            fit_network(source["spec"], X, labels, initial=parent, **OPTIONS)


@pytest.mark.parametrize("bad", [
    {"seed": True}, {"seed": -1}, {"steps": 0}, {"steps": 1001}, {"steps": 1.0},
    {"learning_rate": 0}, {"learning_rate": float("nan")}, {"learning_rate": True},
    {"freeze_encoder": True}, {"freeze_encoder": 0},
])
def test_training_options_fail_closed(bad):
    with pytest.raises(ContractRejected):
        fit_network(specification(), X, Y, **(OPTIONS | bad))


def test_transfer_checks_structure_and_parent_integrity(source):
    with pytest.raises(ContractRejected, match="TRANSFER_STRUCTURE"):
        fit_network(specification("gru"), X, Y, initial=source, **OPTIONS)
    corrupt = deepcopy(source)
    corrupt["center"][0] += 1.0
    with pytest.raises(ContractRejected, match="DIGEST"):
        fit_network(source["spec"], X, Y, initial=corrupt, **OPTIONS)


@pytest.mark.parametrize("bad", [
    {"schema": "unknown"}, {"extra": 0}, {"class_counts": [0, 1]}, {"center": [0.0]},
    {"scale": [0.0, 1.0]}, {"scale": [1.0, float("inf")]}, {"freeze_encoder": True},
    {"trainable_parameters": 1}, {"parent_weight_sha256": "bad"}, {"weights": {}},
    {"weight_sha256": "0" * 64}, {"encoder_sha256": "0" * 64},
])
def test_invalid_artifacts_rejected_even_if_outer_hash_recomputed(source, bad):
    forged = source | bad
    forged.pop("artifact_sha256")
    try:
        forged["artifact_sha256"] = _fingerprint(forged)
    except ValueError:  # Non-finite values cannot be encoded as canonical JSON.
        forged["artifact_sha256"] = source["artifact_sha256"]
    with pytest.raises(ContractRejected):
        load_predictor(forged)


def test_host_autocast_does_not_change_fit_or_predictions():
    spec = structures(1, 32, families=["cnn1d"], widths=[6], kernels=[3],
                      max_parameters=100, max_candidates=1)[0]
    x = torch.randn(128, 32, 1, generator=torch.Generator().manual_seed(123)).tolist()
    test = torch.randn(999, 32, 1, generator=torch.Generator().manual_seed(444)).tolist()
    options = {"seed": 2026, "steps": 10, "learning_rate": .02}
    artifact = fit_network(spec, x, [0, 1] * 64, **options)
    predict = load_predictor(artifact)
    baseline = predict(test)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        assert fit_network(spec, x, [0, 1] * 64, **options) == artifact
        assert predict(test) == baseline
        assert torch.is_autocast_enabled("cpu")
