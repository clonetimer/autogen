"""Unlabelled pretraining changes an encoder while preserving the classifier."""
from copy import deepcopy
import json
import math

import pytest

torch = pytest.importorskip("torch")

from phm_design.industrial import self_supervised as ssl
from phm_design.industrial.networks import structures
from phm_design.industrial.neural_fit import fit_network, load_predictor
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.contracts import _fingerprint


FIT = dict(seed=2026, steps=10, learning_rate=.02)
TRIAL = {"budget": {"max_fit_seconds": 120, "max_memory_mb": 256}}
OPTIONS = dict(seed=2026, steps=12, learning_rate=.01, trial=TRIAL)


def signals(samples=32, gain=1.):
    return [[[1 + gain * math.sin(math.tau * f * t / samples + p),
              2 * gain * math.sin(math.tau * (f - 1) * t / samples + p)]
             for t in range(samples)] for f in (2, 9) for p in (0., .5, 1., 1.5)]


X = signals(gain=.75)
Y = [0] * 4 + [1] * 4


def supervised(family="cnn1d", samples=32):
    spec = structures(2, samples, families=[family], widths=[6], kernels=[3],
                      max_candidates=1, max_parameters=1000)[0]
    return fit_network(spec, signals(samples), Y, **FIT)


@pytest.fixture(scope="module")
def source():
    return supervised()


@pytest.mark.parametrize("family", ["cnn1d", "tcn", "gru"])
def test_encoder_only_update_reproducible_and_compatible(family):
    parent = supervised(family)
    before = deepcopy((parent, X, OPTIONS))
    state = torch.get_rng_state()
    intermediate, receipt = ssl.pretrain_encoder(parent, X, **OPTIONS)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        assert ssl.pretrain_encoder(parent, X, **OPTIONS) == (intermediate, receipt)
        assert torch.is_autocast_enabled("cpu")
    assert torch.equal(torch.get_rng_state(), state)
    assert receipt["objective"] == "MASKED_AUTOCORRELATION"
    assert receipt["lags"] == [1, 2, 4] and receipt["mask_samples"] == 8
    assert receipt["valid_window_channels"] == len(X) * 2
    assert receipt["input_sha256"] == _fingerprint(X)
    assert receipt["actual_fit_calls"] == 1
    assert receipt["initial_loss"] > receipt["final_loss"] >= 0
    assert receipt["projection_parameters"] == (42 if family == "gru" else 78)
    assert receipt["encoder_parameters"] + receipt["projection_parameters"] == receipt["trainable_parameters"]
    assert receipt["encoder_sha256"] == intermediate["encoder_sha256"] != parent["encoder_sha256"]
    assert receipt["artifact_sha256"] == intermediate["artifact_sha256"]
    assert receipt["parent_artifact_sha256"] == parent["artifact_sha256"]
    assert intermediate["parent_weight_sha256"] == parent["weight_sha256"]
    assert parent["weights"].keys() == intermediate["weights"].keys()
    for name in ("head.weight", "head.bias"):
        assert parent["weights"][name] == intermediate["weights"][name]
    for field in ("center", "scale", "class_counts", "spec"):
        assert parent[field] == intermediate[field]
    decoded = json.loads(json.dumps(intermediate, allow_nan=False))
    assert load_predictor(decoded)(X) == load_predictor(intermediate)(X)
    final = fit_network(parent["spec"], X, Y, initial=decoded, freeze_encoder=True, **FIT)
    assert final["encoder_sha256"] == intermediate["encoder_sha256"]
    assert final["parent_weight_sha256"] == intermediate["weight_sha256"] != final["weight_sha256"]
    intermediate["weights"].clear()
    intermediate["scale"].clear()
    assert (parent, X, OPTIONS) == before


def test_autocorrelation_tracks_temporal_order_and_cancels_offsets_and_gains():
    x = torch.tensor([[[1., 1.], [-1., 1.], [1., -1.], [-1., -1.]]], dtype=torch.float64)
    expected = torch.tensor([[[-.75, .5], [.25, -.5]]])
    for raw in (x, 2. * x + 1.e9, -.5 * x):
        target, valid = ssl._autocorrelation(raw, [1, 2])
        assert torch.equal(target, expected)
        assert valid.all()


def test_masks_are_contiguous_shared_and_resampled_per_window():
    x = torch.ones(20, 16, 2)
    rng = torch.Generator().manual_seed(42)
    masked = ssl._mask(x, 4, rng)
    assert torch.equal(masked[:, :, 0], masked[:, :, 1])
    assert torch.all(x == 1.)
    starts = []
    for row in masked:
        zeros = (row[:, 0] == 0).nonzero().flatten().tolist()
        assert zeros == list(range(zeros[0], zeros[0] + 4))
        starts.append(zeros[0])
    assert len(set(starts)) > 1
    assert not torch.equal(ssl._mask(x, 4, rng), masked)


def test_degenerate_channels_excluded_individually(source):
    x = deepcopy(X)
    x[0] = [[.125, .125]] * 32
    for sample in x[1]:
        sample[0] = 42.
    _, receipt = ssl.pretrain_encoder(source, x, **OPTIONS)
    assert receipt["valid_window_channels"] == 2 * len(X) - 3
    for i, window in enumerate(x):
        for sample in window:
            sample[1] = i * .1
    with pytest.raises(ContractRejected, match="SSL_CONSTANT_CHANNEL"):
        ssl.pretrain_encoder(source, x, **OPTIONS)


def test_short_windows_keep_only_supported_lags():
    _, receipt = ssl.pretrain_encoder(supervised(samples=4), signals(4)[:2], **OPTIONS)
    assert receipt["mask_samples"] == 1 and receipt["lags"] == [1, 2]
    with pytest.raises(ContractRejected, match="SSL_MINIMUM_DATA"):
        ssl.pretrain_encoder(supervised(samples=3), signals(3), **OPTIONS)


def test_reject_linear_and_unverified_parent(source):
    with pytest.raises(ContractRejected, match="SSL_LEARNED_ENCODER_REQUIRED"):
        ssl.pretrain_encoder(supervised("linear"), X, **OPTIONS)
    altered = deepcopy(source)
    altered["weights"]["head.weight"][0][0] += .1
    with pytest.raises(ContractRejected, match="NEURAL_ARTIFACT_DIGEST"):
        ssl.pretrain_encoder(altered, X, **OPTIONS)


@pytest.mark.parametrize("x", [
    [], X[:1], [X[0][:-1], X[1]], [{"label": "NORMAL", "values": X[0]}] * 2,
    [[[True, 0.]] * 32] * 2, [[[float("nan"), 0.]] * 32] * 2,
    [[["1", 0.]] * 32] * 2, X[:1] * 10001,
])
def test_bad_input_never_trains(source, x, monkeypatch):
    monkeypatch.setattr(torch.optim, "Adam", lambda *a, **k: pytest.fail("trained invalid data"))
    with pytest.raises(ContractRejected):
        ssl.pretrain_encoder(source, x, **OPTIONS)


@pytest.mark.parametrize("override", [
    {"trial": {}}, {"trial": {"budget": {"max_fit_seconds": True, "max_memory_mb": 1}}},
    {"trial": {"budget": {"max_fit_seconds": 10, "max_memory_mb": 1}}},
    {"learning_rate": float("inf")}, {"seed": -1}, {"steps": 0}, {"steps": 1001},
])
def test_limits_before_training(source, monkeypatch, override):
    monkeypatch.setattr(torch.optim, "Adam", lambda *a, **k: pytest.fail("trained over budget"))
    with pytest.raises(ContractRejected):
        ssl.pretrain_encoder(source, X * 10, **{**OPTIONS, **override})


def test_projection_overhead_counts_toward_budget(source):
    # The base network fits in 1 MiB for this batch. The extra SSL tensors do not.
    trial = {"budget": {"max_fit_seconds": 10, "max_memory_mb": 1}}
    x = X * 4
    assert ssl.check_fit_budget(source["spec"], len(x), trial) < 1024**2
    with pytest.raises(ContractRejected, match="SSL_MEMORY_ESTIMATE"):
        ssl.pretrain_encoder(source, x, **dict(OPTIONS, trial=trial))


def test_no_silent_no_op_or_time_overrun(source, monkeypatch):
    with pytest.raises(ContractRejected, match="SSL_ENCODER_UNCHANGED"):
        ssl.pretrain_encoder(source, X, **dict(OPTIONS, learning_rate=1e-100))
    monkeypatch.setattr(ssl, "perf_counter", iter([1, 122]).__next__)
    with pytest.raises(ContractRejected, match="SSL_POSTHOC_FIT_SECONDS_EXCEEDED"):
        ssl.pretrain_encoder(source, X, **OPTIONS)


def test_nonfinite_objective_rejected(source, monkeypatch):
    monkeypatch.setattr(ssl.F, "mse_loss", lambda *_: torch.tensor(float("inf")))
    with pytest.raises(ContractRejected, match="SSL_NONFINITE_LOSS"):
        ssl.pretrain_encoder(source, X, **OPTIONS)
