"""Device-weighted affine adaptation of unlabelled target windows."""
from copy import deepcopy
import json
from math import sqrt

import pytest

torch = pytest.importorskip("torch")

from phm_design.industrial.domain_alignment import align_channels
from phm_design.industrial.networks import structures
from phm_design.industrial.neural_fit import fit_network, predict_network
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.contracts import _fingerprint


def windows(levels, *, shift=0, gain=1):
    return [[[3 + shift + 2 * gain * v, 10 + 4 * v] for _ in range(8)] for v in levels]


LEVELS = [-1, 1, -1, 1]
X = windows(LEVELS)
DEVICES = ["b", "b", "a", "a"]


def fit(x, family="linear"):
    spec = structures(2, 8, families=[family], widths=[4], kernels=[3],
                      max_parameters=2000, max_candidates=1)[0]
    return fit_network(spec, x, [0, 1, 0, 1], seed=19, steps=3, learning_rate=.04)


@pytest.fixture(scope="module")
def source():
    return fit(X)


@pytest.mark.parametrize("family", ["linear", "cnn1d", "tcn", "gru"])
def test_affine_recovery_preserves_weights_and_normalized_inference(family):
    parent = fit(X, family)
    target = [[[11 + 3 * a, -1 + .5 * b] for a, b in window] for window in X]
    original = deepcopy((parent, target))
    state = torch.get_rng_state()
    aligned, audit = align_channels(parent, target, DEVICES)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert align_channels(parent, target, DEVICES) == (aligned, audit)
    assert torch.equal(state, torch.get_rng_state())
    assert (parent, target) == original
    assert aligned["artifact_sha256"] != parent["artifact_sha256"]
    assert aligned["weights"] is not parent["weights"]
    for key in parent.keys() - {"artifact_sha256", "center", "scale"}:
        assert aligned[key] == parent[key]
    loaded, report = json.loads(json.dumps([aligned, audit], allow_nan=False))
    assert predict_network(loaded, target) == predict_network(parent, X)
    assert report["device_counts"] == {"a": 2, "b": 2}
    assert report["trainable_parameters"] == 0 and report["windows"] == 4
    assert report["parent_artifact_sha256"] == parent["artifact_sha256"]
    assert report["artifact_sha256"] == loaded["artifact_sha256"]
    assert report["weight_sha256"] == parent["weight_sha256"]
    checksum = report.pop("receipt_sha256")
    assert checksum == _fingerprint(report)
    for channel, ratio, bias in zip(report["channels"], (3, .5), (11, -1), strict=True):
        assert channel["gain"] == pytest.approx(1 / ratio)
        assert channel["offset"] == pytest.approx(-bias / ratio)
        assert channel["before"]["std"] == pytest.approx(ratio)
        assert channel["after"] == pytest.approx({"mean": 0, "std": 1})
        assert channel["residual"] == pytest.approx({"mean": 0, "std": 0})


def test_equal_mass_per_device_includes_between_device_variance(source):
    # Device A has mean 0 and variance 1 in source coordinates, B has mean 2
    # and variance 1. Equal mixing gives mean 1 and variance 2.
    x = windows([-1, 1, 1, 3, 1, 3])
    devices = ["a"] * 2 + ["b"] * 4
    new, audit = align_channels(source, x, devices)
    assert new["center"] == [5., 14.]
    assert new["scale"] == pytest.approx([2 * sqrt(2), 4 * sqrt(2)])
    assert audit["device_counts"] == {"a": 2, "b": 4}
    shorter, other = align_channels(source, x[:4], devices[:4])
    assert shorter == new and audit["input_sha256"] != other["input_sha256"]
    reordered, reordered_audit = align_channels(source, x[::-1], devices[::-1])
    assert reordered == new
    assert audit["input_sha256"] != reordered_audit["input_sha256"]


def test_identity_and_high_offset_sensor(source):
    original, _ = align_channels(source, X, DEVICES, max_gain=1)
    # The source uses torch.std_mean, which can differ in the final FP64 bit.
    assert original["center"] == pytest.approx(source["center"])
    assert original["scale"] == pytest.approx(source["scale"])
    assert predict_network(original, X) == predict_network(source, X)
    target = windows(LEVELS, shift=1e11, gain=.5)
    aligned, _ = align_channels(source, target, DEVICES)
    assert aligned["scale"] == [1., 4.]
    assert predict_network(aligned, target) == predict_network(source, X)


@pytest.mark.parametrize("gain", [.25, 4])
def test_gain_boundary_inclusive(source, gain):
    target = windows(LEVELS, gain=gain)
    aligned, _ = align_channels(source, target, DEVICES, max_gain=4.)
    assert aligned["scale"][0] == 2 * gain
    with pytest.raises(ContractRejected, match="ALIGNMENT_GAIN_OUT_OF_RANGE"):
        align_channels(source, target, DEVICES, max_gain=3.99)


@pytest.mark.parametrize("limit", [True, None, .9, float("inf"), float("nan"), 10**400])
def test_invalid_limits(source, limit):
    with pytest.raises(ContractRejected, match="ALIGNMENT_GAIN_LIMIT"):
        align_channels(source, X, DEVICES, max_gain=limit)


@pytest.mark.parametrize("devices", [None, [], [1] * 4, ["bad/id"] * 4, [""] * 4, ("a",) * 4])
def test_device_identity_contract(source, devices):
    with pytest.raises(ContractRejected, match="ALIGNMENT_DEVICE_IDS"):
        align_channels(source, X, devices)


def test_flat_device_cannot_hide_behind_pooled_variance(source):
    with pytest.raises(ContractRejected, match="ALIGNMENT_SOURCE_SCALE_FLOOR"):
        align_channels(fit(windows(LEVELS, gain=0)), X, DEVICES)
    with pytest.raises(ContractRejected, match="ALIGNMENT_TARGET_SCALE_COLLAPSE"):
        align_channels(source, windows([1, 1, -1, 1]), DEVICES)
    with pytest.raises(ContractRejected, match="ALIGNMENT_WINDOWS_PER_DEVICE"):
        align_channels(source, X, ["a", "b", "a", "a"])


@pytest.mark.parametrize("value", [1e13, float("nan"), float("inf"), None, True])
def test_reject_nonfinite_invalid_or_unbounded_samples(source, value):
    invalid = deepcopy(X)
    invalid[0][0][0] = value
    with pytest.raises(ContractRejected, match="NEURAL_WINDOW_VALUES"):
        align_channels(source, invalid, DEVICES)


def test_existing_data_limits_shapes_and_weight_hashes(source):
    with pytest.raises(ContractRejected, match="NEURAL_DATA_BUDGET"):
        align_channels(source, X * 2501, DEVICES * 2501)
    with pytest.raises(ContractRejected, match="NEURAL_WINDOW_VALUES"):
        align_channels(source, [w[:-1] for w in X], DEVICES)
    with pytest.raises(ContractRejected, match="NEURAL_ARTIFACT_DIGEST"):
        align_channels({**source, "scale": [2., 5.]}, X, DEVICES)
