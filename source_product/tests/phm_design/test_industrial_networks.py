"""Architecture search, feature extraction and safe tensor interchange."""
import json

import pytest

torch = pytest.importorskip("torch")

from phm_design.industrial.networks import (
    build_network, dump_weights, restore_network, structures,
)
from phm_design.industrial_contracts import ContractRejected


FAMILIES = ["linear", "cnn1d", "tcn", "gru"]


def search(**changes):
    options = dict(channels=2, samples=8, families=FAMILIES, widths=[4, 8], kernels=[3, 5],
                   max_parameters=1000, max_candidates=64)
    return structures(**{**options, **changes})


def test_round_robin_respects_budgets_and_ignores_unused_axes():
    variants = search()
    assert len({s["id"] for s in variants}) == len(variants) == 1 + 4 + 4 + 2
    assert variants == search(widths=[8, 4], kernels=[5, 3])
    assert search(max_candidates=4) == variants[:4]
    assert [s["family"] for s in variants[:7]] == FAMILIES + FAMILIES[1:]
    assert all(s["kernel"] == 0 for s in variants if s["family"] in ("linear", "gru"))
    assert search(max_parameters=9) == []
    assert search(max_parameters=10) == variants[:1]
    assert [s["family"] for s in search(samples=2)] == ["linear", "gru", "gru"]
    assert [s["family"] for s in search(families=["tcn", "gru", "cnn1d"],
                                        max_parameters=106, max_candidates=2)] == ["gru", "cnn1d"]
    # The largest TCN exceeds the absolute budget even with the highest user cap.
    assert not search(families=["tcn"], samples=128, channels=128, widths=[128],
                      kernels=[31], max_parameters=1_000_000)


@pytest.mark.parametrize("changes", [
    {"families": []}, {"families": ["cnn1d", "cnn1d"]}, {"families": ["custom"]},
    {"families": "gru"}, {"channels": True}, {"channels": 129}, {"samples": 1},
    {"samples": 4097}, {"widths": [0]}, {"widths": [2.0]}, {"kernels": [4]},
    {"kernels": [True]}, {"kernels": [33]}, {"max_parameters": 1_000_001},
    {"max_candidates": 65}, {"max_candidates": 0},
])
def test_invalid_search_domain_fails_closed(changes):
    with pytest.raises(ContractRejected):
        search(**changes)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(("channels", "samples"), [(1, 8), (4, 128)])
def test_reproducible_trainable_models_and_json_round_trip(family, channels, samples):
    spec = search(families=[family], channels=channels, samples=samples)[0]
    rng = torch.get_rng_state().clone()
    model = build_network(spec, seed=73)
    assert model.training and all(p.requires_grad for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == spec["parameters"]
    x = torch.linspace(-1, 1, 3 * samples * channels, dtype=torch.float32).view(3, samples, channels)
    logits = model(x)
    assert logits.shape == (3, 2) and logits.dtype == torch.float32
    assert torch.equal(logits, model.head(model.encoder(x)))
    assert torch.equal(logits, build_network(spec, 73)(x))
    assert not torch.equal(logits, build_network(spec, 72)(x))
    logits.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    state = dump_weights(model)
    assert all(k.startswith(("encoder.", "head.")) for k in state)
    clone = restore_network(*json.loads(json.dumps([spec, state], allow_nan=False)))
    assert not clone.training and torch.equal(logits, clone(x))
    state["head.bias"][0] = 100.
    assert torch.equal(logits, clone(x)) and torch.equal(logits, model(x))
    assert torch.equal(torch.get_rng_state(), rng)

    clone.train()
    clone.encoder.requires_grad_(False)
    clone(x).mean().backward()
    assert all(p.grad is None for p in clone.encoder.parameters())
    assert all(p.grad is not None for p in clone.head.parameters())


def test_linear_is_population_statistics_and_learned_encoders_see_temporal_order():
    x = torch.arange(16, dtype=torch.float32).view(1, 8, 2)
    statistics, *learned = [build_network(s, 2).encoder for s in search(max_candidates=4)]
    assert not list(statistics.parameters())
    assert torch.equal(statistics(x), torch.cat((x.mean(1), x.std(1, correction=0)), 1))
    assert torch.equal(statistics(x), statistics(x.flip(1)))
    for encoder in learned:
        assert not torch.allclose(encoder(x), encoder(x.flip(1)))


@pytest.mark.parametrize("changes", [
    {"id": "other"}, {"family": "__import__"}, {"parameters": 11},
    {"parameters": 10.0}, {"width": False}, {"kernel": 0.0}, {"width": 1},
    {"channels": 10**10}, {"extra": []},
])
def test_cannot_forge_spec_or_parameter_count(changes):
    spec = {**search()[0], **changes}
    with pytest.raises(ContractRejected):
        build_network(spec, 0)
    with pytest.raises(ContractRejected):
        restore_network(spec, {})


def test_rejects_bad_seed_and_bad_window_inputs():
    spec = search()[0]
    for seed in (True, -1, 2**32):
        with pytest.raises(ContractRejected, match="NETWORK_SEED"):
            build_network(spec, seed)
    model = build_network(spec, 0)
    for x in ([], torch.zeros(0, 8, 2), torch.zeros(3, 2, 8), torch.zeros(3, 8, 3),
              torch.zeros(3, 8, 2, dtype=torch.float64), torch.full((3, 8, 2), torch.nan)):
        with pytest.raises(ContractRejected, match="NETWORK_INPUT"):
            model(x)


def test_only_exact_bounded_numeric_arrays_can_be_restored():
    spec = search(families=["tcn"])[0]
    model = build_network(spec, 0)
    weights = dump_weights(model)
    for bad in (None, {}, {**weights, "extra": 0}, {**weights, "head.weight": [0, 0]},
                {**weights, "head.bias": (0, 0)}, {**weights, "head.bias": [0] * 10_000},
                {**weights, "encoder.conv.weight": [[[1.]]] * 4}):
        with pytest.raises(ContractRejected, match="NETWORK_WEIGHT"):
            restore_network(spec, bad)
    for value in (float("nan"), float("inf"), -1e100, 10**1000, True, "0", [], None):
        weights["encoder.conv.weight"][0][0][0] = value
        with pytest.raises(ContractRejected, match="NETWORK_WEIGHT_VALUE"):
            restore_network(spec, weights)
    with torch.no_grad():
        model.head.bias[0] = float("nan")
    with pytest.raises(ContractRejected, match="NETWORK_WEIGHTS"):
        dump_weights(model)
    model.head = torch.nn.Linear(100, 2, device="meta")
    with pytest.raises(ContractRejected, match="NETWORK_WEIGHT_SHAPE"):
        dump_weights(model)
