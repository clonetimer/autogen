"""Synthetic thermal checks operate on TRAIN devices only."""
import numpy as np
import pytest

from examples.mechanism.thermal_study import TRAIN_IDS, VALIDATION_IDS, device, knowledge
from phm_design.mechanism_selection import select_components


def test_thermal_fixture_split_and_device_identity():
    assert TRAIN_IDS == ("train_1", "train_2", "train_3", "train_4")
    assert set(TRAIN_IDS).isdisjoint(VALIDATION_IDS)
    with pytest.raises(ValueError, match="UNKNOWN_THERMAL_DEVICE"):
        device("train_5")
    signals = []
    for name in TRAIN_IDS:
        x, y = device(name)
        assert x.shape == (24, 16, 5) and x.dtype == np.float32 and np.isfinite(x).all()
        assert y.shape == (24,) and y.dtype == np.int64
        assert np.bincount(y).tolist() == [12, 12]
        x2, y2 = device(name)
        assert np.array_equal(x, x2) and np.array_equal(y, y2)
        assert not any(np.array_equal(x, other) for other in signals)
        signals.append(x)
        inlet, outlet, delta, backup, run = x.transpose(2, 0, 1)
        assert np.array_equal(inlet, backup)
        assert set(np.unique(run)) == {0, 1}
        assert (run[:, [0, -1]] == 0).all() and (run.sum(axis=1) > 0).all()
        # The separate differential measurement is noisy even in normal cycles.
        residual = delta - (inlet - outlet)
        assert residual[y == 0].std() > 0
        active_mean = (residual * run).sum(axis=1) / run.sum(axis=1)
        assert active_mean[y == 1].mean() > active_mean[y == 0].mean()


def test_eight_common_thermal_candidates_follow_from_train_evidence():
    card = knowledge()
    names = [c["id"] for c in card["channels"]]
    units = [c["unit"] for c in card["channels"]]
    assert names == ["T_in", "T_out", "delta", "backup", "run"]
    assert all(c["use"] == "input" for c in card["channels"])
    groups = []
    for name in TRAIN_IDS:
        x, _ = device(name)
        segments = np.repeat(np.arange(24), 16)
        sample = (names, units, np.concatenate(x), segments, len(segments), name)
        plan = select_components(card, sample, task="classification", data_role="TRAIN",
                                 resource_limits={"max_parameters": 3_000_000, "max_latency_ms": 100.0})
        assert plan["input_channels"] == names
        candidates = {(c["component_id"], tuple(c["channels"])): c["sample_count"]
                      for c in plan["candidates"] if c["status"] == "ELIGIBLE"}
        assert candidates["transient_tcn", ("T_in", "T_out")] == 24 * 15
        assert candidates["multiscale_temporal", ("T_in", "T_out")] == 24 * 15
        for op in ("differentiable_physics", "physics_residual_learner"):
            assert candidates[op, ("T_in", "T_out", "delta", "run")] == int(x[..., 4].sum())
        groups.append(set(candidates))
    assert {component for component, _ in set.intersection(*groups)} == {
        "transient_tcn", "multiscale_temporal", "slow_dynamics_ssm", "shared_group_encoder",
        "equipment_topology_gnn", "conditional_state_transition", "differentiable_physics",
        "physics_residual_learner",
    }
