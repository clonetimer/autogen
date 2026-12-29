"""Exercise the optional provider boundary and real native health scoring."""

from math import inf, nan
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from phm_design.industrial.health_bridge import native_health
from phm_design.industrial_contracts import ContractRejected


REFERENCE = [[[x, x], [-x, -x]] for x in (1.0, 2.0, 3.0)]
QUERY = [[[1.0, 1.0], [-1.0, -1.0]], [[1.0, -1.0], [-1.0, 1.0]]]
METADATA = dict(channels=["current", "pressure"], units=["A", "bar"], sampling_hz=10.0)


@pytest.mark.parametrize("rate", [None, True, 0, -1, "100", nan, inf, 1e9])
def test_physical_clock_required(rate):
    with pytest.raises(ContractRejected, match="SAMPLING_HZ"):
        native_health(REFERENCE, QUERY, **{**METADATA, "sampling_hz": rate})


def test_missing_clock_rejected():
    with pytest.raises(ContractRejected, match="SAMPLING_HZ"):
        native_health(REFERENCE, QUERY, channels=METADATA["channels"], units=METADATA["units"])


@pytest.mark.parametrize("metadata", [
    {"channels": ["current", "current"]},
    {"channels": ["current", "ground_truth"]},
    {"units": ["A"]},
    {"units": ["A", " "]},
])
def test_channel_contract(metadata):
    with pytest.raises(ContractRejected, match="CHANNEL"):
        native_health(REFERENCE, QUERY, **{**METADATA, **metadata})


@pytest.mark.parametrize("bad", [
    [], [[]], [[1.0, 2.0]], [[[1.0], [2.0]]], [[[1.0, 1.0]]],
    [[[True, 1.0], [0, 0]]], [[["1", 0], [0, 0]]], [[[nan, 0], [0, 0]]],
    [[[inf, 0], [0, 0]]], [QUERY[0], [[1, 2]]],
])
def test_malformed_reference_and_query_rejected_before_import(monkeypatch, bad):
    monkeypatch.setitem(sys.modules, "torch_like.diagnostics", None)
    for reference, query in ((bad, QUERY), (REFERENCE, bad)):
        with pytest.raises(ContractRejected, match="BATCH|WINDOW|CHANNEL|MEASUREMENT|REFERENCE"):
            native_health(reference, query, **METADATA)


def test_no_provider_never_substitutes_another_estimator(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_like.diagnostics", None)
    with pytest.raises(ContractRejected, match="DIAGNOSTICS_UNAVAILABLE"):
        native_health(REFERENCE, QUERY, **METADATA)


def test_reference_is_the_only_fit_input(monkeypatch):
    calls = []

    class Spy:
        def fit(self, batch):
            calls.append(("fit", batch))
            return self

        def deviation(self, batch):
            calls.append(("deviation", batch))
            return np.array([1.0, 3.0])

        def score(self, batch):
            calls.append(("score", batch))
            return SimpleNamespace(values=np.array([0.8, 0.2]))

    def batch(data, **kwargs):
        assert kwargs == dict(channel_names=("current", "pressure"), units=("A", "bar"), sample_rate_hz=10.0)
        return data

    provider = SimpleNamespace(SignalBatch=batch, MahalanobisHealthIndex=Spy)
    monkeypatch.setitem(sys.modules, "torch_like.diagnostics", provider)
    assert native_health(REFERENCE, QUERY, **METADATA) == [
        {"deviation": 1.0, "health_index": 0.8}, {"deviation": 3.0, "health_index": 0.2},
    ]
    assert calls == [("fit", REFERENCE), ("deviation", QUERY), ("score", QUERY)]


@pytest.mark.parametrize("deviations,indices", [
    ([1.0], [0.8, 0.3]),
    ([1.0, 2.0], [0.8, nan]),
    ([1.0, -1.0], [0.8, 0.3]),
    ([1.0, 2.0], [1.8, 0.3]),
])
def test_invalid_provider_scores_never_enter_report(monkeypatch, deviations, indices):
    fitted = SimpleNamespace(
        deviation=lambda _: np.asarray(deviations),
        score=lambda _: SimpleNamespace(values=np.asarray(indices)),
    )
    provider = SimpleNamespace(
        SignalBatch=lambda data, **_: data,
        MahalanobisHealthIndex=lambda: SimpleNamespace(fit=lambda _: fitted),
    )
    monkeypatch.setitem(sys.modules, "torch_like.diagnostics", provider)
    with pytest.raises(ContractRejected, match="HEALTH_INVALID"):
        native_health(REFERENCE, QUERY, **METADATA)


def test_native_covariance_detects_correlation_break_without_query_leakage():
    diagnostics = pytest.importorskip("torch_like.diagnostics")
    metadata = dict(sample_rate_hz=10.0, channel_names=("current", "pressure"), units=("A", "bar"))
    model = diagnostics.MahalanobisHealthIndex().fit(diagnostics.SignalBatch(REFERENCE, **metadata))
    query = diagnostics.SignalBatch(QUERY, **metadata)
    results = native_health(REFERENCE, QUERY, **METADATA)
    assert [r["health_index"] for r in results] == pytest.approx(model.score(query).values)
    assert [r["deviation"] for r in results] == pytest.approx(model.deviation(query))
    assert 0 <= results[1]["health_index"] < results[0]["health_index"] <= 1
    assert native_health(REFERENCE, QUERY[:1], **METADATA) == results[:1]
