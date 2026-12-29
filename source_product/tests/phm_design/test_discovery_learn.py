"""Only synthetic contexts, from training-only fitting to numeric replay."""
from copy import deepcopy
import json

import numpy as np
import pytest

from phm_design.composition import default_components
from phm_design.discovery.learn import fit_models, fit_ridge, predict
from phm_design.io import digest


def _pairs(n=64):
    x = np.random.default_rng(6).normal(size=(n, 3))
    # A narrow fluctuation at a large offset would disappear in FP32.
    y = np.stack([1e6 + x[:, 0]*1e-4, x[:, 1] - 2*x[:, 0]], axis=1)
    return x, y


@pytest.fixture(scope="module")
def models():
    pytest.importorskip("torch")
    return fit_models(*_pairs(), default_components(), steps=10)


def test_cpu_shapes_matched_provenance_and_json_replay(models):
    assert [m["id"] for m in models] == ["ridge", "mlp_11", "mlp_29", "mlp_47"]
    assert [m["seed"] for m in models] == [None, 11, 29, 47]
    assert len({m["train_sha256"] for m in models}) == 1
    assert len({m["artifact_sha256"] for m in models}) == 4
    x, y = _pairs()
    for m in models:
        assert m["train_rows"] == len(x)
        np.testing.assert_allclose(m["x_scaler"]["center"], x.mean(0))
        np.testing.assert_allclose(m["y_scaler"]["scale"], y.std(0))
        assert m["parameters"] == (8 if m["kind"] == "ridge" else 50)
        assert m["macs_per_context"] == (6 if m["kind"] == "ridge" else 40)
        recovered = json.loads(json.dumps(m, allow_nan=False))
        yhat = predict(m, x)
        assert yhat.dtype == np.float64 and yhat.shape == y.shape
        assert np.isfinite(yhat).all() and yhat[:, 0].std() > 0.
        np.testing.assert_array_equal(yhat, predict(recovered, x))
        # Later query inputs never influence earlier estimates via batch statistics.
        changed = x.copy()
        changed[-1] = 1e4
        np.testing.assert_array_equal(predict(recovered, changed)[:-1], yhat[:-1])
        assert m == recovered


def test_ridge_closed_form_matches_standardized_system():
    x, y = _pairs()
    ridge = fit_ridge(x, y, default_components())
    xz, yz = [(a - a.mean(0))/a.std(0) for a in (x, y)]
    w = np.linalg.solve(xz.T @ xz + np.eye(3), xz.T @ yz)
    np.testing.assert_allclose(ridge["weights"]["coef"], w, atol=1e-10)
    np.testing.assert_allclose(predict(ridge, x), (xz @ w)*y.std(0) + y.mean(0), atol=1e-10)


def test_standalone_ridge_matches_shared_candidate(models):
    assert fit_ridge(*_pairs(), default_components()) == models[0]


def test_constant_dimensions_do_not_inject_effects(models):
    x, y = _pairs(n=16)
    x[:, 1] = 0.1
    y[:, 1] = 0.1
    fitted = fit_models(x, y, default_components(), seeds=[3], steps=5)
    for m in fitted:
        other = x.copy()
        other[:, 1] = -999
        assert m["x_scaler"]["scale"][1] == m["y_scaler"]["scale"][1] == 0
        np.testing.assert_array_equal(predict(m, x), predict(m, other))
        np.testing.assert_array_equal(predict(m, x)[:, 1], 0.1)
    fitted[0]["x_scaler"]["center"][0] = 42.
    assert fitted[1]["x_scaler"]["center"][0] != 42.


def test_determinism_cpu_rng_and_training_evidence(models):
    import torch
    state = torch.random.get_rng_state()
    threads = torch.get_num_threads()
    x, y = _pairs()
    saved = x.copy()
    with torch.inference_mode():
        replay = fit_models(x, y, default_components(), steps=10)
    np.testing.assert_array_equal(saved, x)
    assert replay == models
    assert torch.equal(torch.random.get_rng_state(), state)
    assert torch.get_num_threads() == threads
    y[-1, 1] += 1
    updated = fit_models(x, y, default_components(), seeds=[11], steps=10)
    assert updated[0]["train_sha256"] != models[0]["train_sha256"]
    assert updated[1]["weights"] != models[1]["weights"]


def test_dense_and_head_are_resolved_by_recipe(models):
    c = default_components()
    for item in c["items"]:
        if item["id"] == "dense":
            item["id"] = "new_projection"
            item["nodes"][0]["args"]["width"] = 5
        if item["id"] == "head":
            item["id"] = "new_output"
    x, y = _pairs()
    _, net = fit_models(x, y[:, :1], c, seeds=(9,), steps=4)
    assert net["feature"] == "new_projection" and net["head"] == "new_output"
    assert net["parameters"] == 26
    assert predict(net, x).shape == (len(x), 1)


@pytest.mark.parametrize("options", [dict(seeds=[]), dict(seeds=[1]*2), dict(seeds=[True]),
                                     dict(seeds=[-1]), dict(seeds=list(range(9))),
                                     dict(steps=257), dict(steps=False)])
def test_reject_invalid_budgets(options):
    with pytest.raises(ValueError, match="SEEDS|STEPS"):
        fit_models(*_pairs(), default_components(), **options)


def test_bad_recipe_and_excessive_work_fail_before_tensor_allocation():
    c = default_components()
    dense = next(v for v in c["items"] if v["id"] == "dense")
    dense["nodes"][0]["args"]["width"] = 128
    with pytest.raises(ValueError, match="BUDGET"):
        fit_models(np.zeros((1000, 256)), np.zeros((1000, 1)), c, steps=256)
    c["items"].remove(dense)
    with pytest.raises(ValueError, match="NEED_DENSE_AND_HEAD"):
        fit_models(*_pairs(), c)


@pytest.mark.parametrize("x,y", [
    ([[0]], [[0]]), ([], []), ([[0], [1]], [0, 1]), ([[0], [1]], [[1]]),
    ([[0], [1]], [[1], [np.nan]]), ([[0], [np.inf]], [[0], [1]]),
    ([[True], [False]], [[0], [1]]), ([["3"], ["4"]], [[0], [1]]),
    (np.zeros((2, 257)), np.zeros((2, 1))), (np.zeros((2, 1)), np.zeros((2, 65))),
])
def test_input_contract(x, y):
    with pytest.raises(ValueError, match="MATRIX|TRAIN_ROWS"):
        fit_models(x, y, default_components())
    with pytest.raises(ValueError, match="MATRIX|TRAIN_ROWS"):
        fit_ridge(x, y, default_components())


def test_replay_rechecks_dimensions_hash_and_finite_values(models):
    x, _ = _pairs()
    for m in models:
        with pytest.raises(ValueError, match="PREDICT_SHAPE"):
            predict(m, x[:, :2])
        bad = deepcopy(m)
        bad["weights"][next(iter(bad["weights"]))][0].pop()
        with pytest.raises(ValueError, match="SNAPSHOT_DIGEST"):
            predict(bad, x)
        bad.pop("artifact_sha256")
        bad["artifact_sha256"] = digest(bad)
        with pytest.raises(ValueError, match="SNAPSHOT_SHAPE"):
            predict(bad, x)
        with pytest.raises(ValueError, match="MATRIX_RANGE"):
            predict(m, [[1, np.inf, 3]])
