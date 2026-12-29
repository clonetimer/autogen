"""Only TRAIN signals are generated for the shifted exchanger checks."""
import numpy as np
import pytest

from examples.mechanism import thermal_shift as shift
from examples.mechanism import thermal_study
from phm_design.mechanism_selection import common_selection, select_components


def test_shift_registry_is_disjoint_and_does_not_change_p4():
    assert shift.TRAIN_IDS == tuple(f"p5_train_{i}" for i in range(1, 7))
    assert shift.VALIDATION_IDS == tuple(f"p5_valid_{i}" for i in range(1, 7))
    assert set(shift.TRAIN_IDS + shift.VALIDATION_IDS).isdisjoint(
        thermal_study.TRAIN_IDS + thermal_study.VALIDATION_IDS)
    assert [shift.profile(n) for n in shift.TRAIN_IDS] == [
        "offset", "offset", "noise", "noise", "load", "load"]
    for invalid in ("train_1", "p5_train_7", "p5_valid_0", None):
        for fn in (shift.profile, shift.device):
            with pytest.raises(ValueError, match="UNKNOWN_SHIFT_DEVICE"):
                fn(invalid)
    old = thermal_study.knowledge()
    updated = shift.knowledge()
    assert updated["channels"] == old["channels"]
    assert updated["relations"] == old["relations"]
    assert "thermal_shift.py" in updated["evidence"][0]["source"]
    assert thermal_study.knowledge() == old


def test_train_cycles_have_independent_controls_and_reproducible_labels(monkeypatch):
    cycles = set()
    for name in shift.TRAIN_IDS:
        x, y = shift.device(name)
        assert x.shape == (32, 16, 5) and x.dtype == np.float32 and np.isfinite(x).all()
        assert y.shape == (32,) and y.dtype == np.int64
        assert np.bincount(y).tolist() == [16, 16]
        x2, y2 = shift.device(name)
        assert np.array_equal(x, x2) and np.array_equal(y, y2)
        run = x[..., 4]
        assert np.array_equal(x[..., 0], x[..., 3])
        assert set(np.unique(run)) == {0, 1}
        assert np.all((run.argmax(1) >= 1) & (run.argmax(1) <= 2))
        assert (run[:, -1] == 0).all()
        assert np.all((run.sum(1) >= 10) & (run.sum(1) <= 13))
        assert (np.abs(np.diff(run, axis=1)).sum(1) == 2).all()
        # Suppressing the intervention must leave labels, noise and controls intact.
        with monkeypatch.context() as m:
            def zero_bias(rng, active):
                affected, bias = shift_bias(rng, active)
                return affected, np.zeros_like(bias)

            shift_bias = shift._intervention
            m.setattr(shift, "_intervention", zero_bias)
            clean, labels = shift.device(name)
        assert np.array_equal(labels, y)
        assert np.array_equal(clean[..., [0, 1, 3, 4]], x[..., [0, 1, 3, 4]])
        delta = x[..., 2] - clean[..., 2]
        assert not delta[y == 0].any()
        for effect, control in zip(delta[y == 1], run[y == 1]):
            first = int(np.argmax(effect > 0))
            assert 5 <= first - control.argmax() <= 7
            affected = (np.arange(16) >= first) & (control == 1)
            assert np.array_equal(effect > 0, affected)
            assert 0.45 <= effect[first] <= 1.05
            np.testing.assert_allclose(effect[affected], effect[first], atol=1e-6)
        cycles.update(row.tobytes() for row in clean)
    assert len(cycles) == 6 * 32


def test_all_eight_families_supported_by_shifted_train_devices():
    card = shift.knowledge()
    ids = [channel["id"] for channel in card["channels"]]
    units = [channel["unit"] for channel in card["channels"]]
    segments = np.repeat(np.arange(32), 16)
    plans = {}
    for name in shift.TRAIN_IDS:
        x, _ = shift.device(name)
        sample = (ids, units, np.concatenate(x), segments, len(segments), name)
        plans[name] = select_components(card, sample, task="classification", data_role="TRAIN",
                                        resource_limits={"max_parameters": 3_000_000,
                                                         "max_latency_ms": 100.0})
        for branch in plans[name]["candidates"]:
            if branch["component_id"] in {"transient_tcn", "multiscale_temporal"}:
                assert branch["sample_count"] == 32 * 15
            if branch["component_id"] in {"differentiable_physics", "physics_residual_learner"}:
                assert branch["sample_count"] == int(x[..., 4].sum())
    plan = common_selection(plans)
    assert plan["input_channels"] == ["T_in", "T_out", "delta", "backup", "run"]
    assert {row["component_id"] for row in plan["candidates"]} == {
        "transient_tcn", "multiscale_temporal", "slow_dynamics_ssm", "shared_group_encoder",
        "equipment_topology_gnn", "conditional_state_transition", "differentiable_physics",
        "physics_residual_learner",
    }
