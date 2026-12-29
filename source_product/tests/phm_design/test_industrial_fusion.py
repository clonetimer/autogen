"""Matched temporal and temporal/spectral alternatives on binary sensor windows."""
from copy import deepcopy
import json
import math

import pytest

torch = pytest.importorskip("torch")

from phm_design.industrial.networks import build_network, dump_weights, restore_network, structures
from phm_design.industrial.neural_fit import fit_network, predict_network
from phm_design.industrial.neural_search import check_fit_budget, search_network
from phm_design.industrial.self_supervised import pretrain_encoder
from phm_design.industrial_contracts import ContractRejected


TRIAL = {
    "task_type": "classification", "validation_target": "unseen_physical_device",
    "input_channels": ["v"], "labels": ["NORMAL", "FAULT"], "healthy_label": "NORMAL",
    "candidate_families": ["cnn1d"],
    "budget": {"seed": 42, "max_trials": 2, "max_fit_seconds": 120, "max_memory_mb": 64},
}


def space(**overrides):
    args = dict(channels=1, samples=32, families=["linear", "cnn1d", "tcn", "gru"],
                widths=[6, 10], kernels=[3, 5], max_parameters=4096, max_candidates=64,
                spectral_fusion=True)
    return structures(**{**args, **overrides})


def test_interleave_matched_alternatives_without_changing_legacy_space():
    plain = space(spectral_fusion=False)
    args = dict(families=["linear", "cnn1d", "tcn", "gru"], widths=[6, 10],
                kernels=[3, 5], max_parameters=4096, max_candidates=64)
    assert plain == structures(1, 32, **args)
    mixed = space()
    assert plain == [s for s in mixed if "fusion" not in s]
    assert len({s["id"] for s in mixed}) == len(mixed) == 2 * len(plain) - 1
    assert space(max_candidates=6) == plain[:4] + [
        {**p, "fusion": "bandpower", "id": p["id"] + "_bandpower",
         "parameters": p["parameters"] + 8} for p in plain[1:3]]
    assert space(max_parameters=57, families=["cnn1d"]) == [plain[1]]
    assert space(max_parameters=58, families=["cnn1d"]) == [plain[1], mixed[4]]
    assert space(families=["linear"]) == plain[:1]


@pytest.mark.parametrize("family", ["cnn1d", "tcn", "gru"])
@pytest.mark.parametrize("samples", [5, 16, 31])
def test_network_preserves_temporal_features_and_restores_exactly(family, samples):
    plain, fused = space(channels=3, samples=samples, families=[family], max_candidates=2)
    rng = torch.get_rng_state()
    reference, model = build_network(plain, 17), build_network(fused, 17)
    x = torch.randn(4, samples, 3, generator=torch.Generator().manual_seed(1), requires_grad=True)
    features = model.encoder(x)
    bands = min(4, samples // 2)
    n = reference.head.in_features
    assert features.shape == (4, model.head.in_features) == (4, n + 3 * bands)
    assert torch.equal(features[:, :n], reference.encoder(x))
    assert fused["parameters"] == plain["parameters"] + 6 * bands
    assert fused["parameters"] == sum(p.numel() for p in model.parameters())
    spectrum = features[:, n:].reshape(4, 3, bands)
    assert spectrum.dtype == torch.float32 and spectrum.device.type == "cpu"
    torch.testing.assert_close(spectrum.sum(2), torch.ones(4, 3))
    shifted = model.encoder(x * torch.tensor([2., -.5, 3.]) + torch.tensor([1., -2., .5]))
    torch.testing.assert_close(shifted[:, n:], features[:, n:])
    logits = model(x)
    logits.square().sum().backward()
    assert torch.isfinite(x.grad).all() and all(torch.isfinite(p.grad).all() for p in model.parameters())
    state = json.loads(json.dumps([fused, dump_weights(model)], allow_nan=False))
    assert torch.equal(logits, restore_network(*state)(x))
    with pytest.raises(ContractRejected, match="NETWORK_WEIGHT"):
        restore_network(fused, dump_weights(reference))
    assert torch.equal(torch.get_rng_state(), rng)


def test_spectral_energy_uses_one_sided_nyquist_and_no_dc():
    fused = space(families=["cnn1d"], channels=2, samples=8)[1]
    model = build_network(fused, 1)
    # cos(pi*t/2) carries half as much energy as the unit Nyquist component.
    signal = torch.tensor([1., 0., -1., 0.] * 2) + torch.tensor([1., -1.] * 4)
    x = torch.stack([signal + 11, torch.full_like(signal, .37)], dim=1).unsqueeze(0)
    x.requires_grad_(True)
    energy = model.encoder(x)[:, -8:]
    torch.testing.assert_close(energy, torch.tensor([[0., 1/3, 0., 2/3, 0., 0., 0., 0.]]))
    model(x).sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(model.encoder(x.detach() * 1e20)[:, -8:]).all()


@pytest.mark.parametrize("invalid", [0, 1, None, "bandpower", []])
def test_strict_opt_in_and_fusion_allowlist(invalid):
    with pytest.raises(ContractRejected, match="SPECTRAL_FUSION"):
        space(spectral_fusion=invalid)
    spec = space(families=["cnn1d"])[1]
    for bad in ({**spec, "fusion": invalid if invalid != "bandpower" else "raw"},
                {**spec, "parameters": spec["parameters"] - 1},
                {**spec, "id": spec["id"].split("_bandpower")[0]},
                {**spec, "side": True}, {**space()[0], "fusion": "bandpower"}):
        with pytest.raises(ContractRejected):
            build_network(bad, 1)
        with pytest.raises(ContractRejected):
            restore_network(bad, {})


def test_fft_workspace_contributes_to_preflight_budget():
    plain, fused = space(families=["cnn1d"], channels=16, widths=[1], samples=64)[:2]
    trial = deepcopy(TRIAL)
    trial["budget"]["max_memory_mb"] = 1
    assert check_fit_budget(plain, 14, trial) < 1024**2
    with pytest.raises(ContractRejected, match="MEMORY_ESTIMATE"):
        check_fit_budget(fused, 14, trial)


def test_matched_fusion_can_win_and_support_cross_device_pretraining():
    # A pointwise convolution with mean/max pooling cannot distinguish
    # permutations. Changing temporal frequency redistributes band power.
    rows, values = [], {}
    signal = [math.cos(2 * math.pi * i / 16) for i in range(16)]
    for i in range(3):
        for label, multiplier in (("NORMAL", 1), ("FAULT", 5)):
            rid = str(len(rows))
            rows.append({"record_id": rid, "physical_id": f"a{i}", "role": "TRAIN", "label": label})
            values[rid] = [[signal[(t * multiplier + i) % 16]] for t in range(16)]
    config = dict(widths=[2], kernels=[1], max_candidates=2, max_parameters=256,
                  steps=24, learning_rate=.05, spectral_fusion=True)
    artifact, report = search_network(rows, values, TRIAL, config)
    assert (artifact, report) == search_network(rows, values, TRIAL, config)
    plain, fused = report["candidates"]
    assert plain["macro_balanced_accuracy"] == .5
    assert fused["worst_endpoint"] == 1
    assert report["actual_fit_calls"] == 7 and report["selected_spec"]["fusion"] == "bandpower"
    assert predict_network(artifact, list(values.values())) == [0, 1] * 3

    options = dict(steps=2, learning_rate=.01, seed=1)
    x = [[[1.2 * t[0]] for t in wave] for wave in values.values()]
    adapted, receipt = pretrain_encoder(artifact, x, trial=TRIAL, **options)
    assert receipt["projection_parameters"] == 3 * (4 + 4 + 1)
    assert adapted["encoder_sha256"] != artifact["encoder_sha256"]
    frozen = fit_network(artifact["spec"], x, [0, 1] * 3, initial=adapted,
                         freeze_encoder=True, **options)
    assert frozen["encoder_sha256"] == adapted["encoder_sha256"]
    assert frozen["spec"]["fusion"] == "bandpower"
