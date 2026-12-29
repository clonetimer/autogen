"""P5 guards using training devices or deliberately substituted smoke windows only."""
from copy import deepcopy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from phm_design.io import read_json, seal, write_json
from scripts import run_mechanism_shift as run
from scripts import mechanism_shift_trials as trials


def test_grid_is_paired_and_requires_the_core():
    assert len(trials.GRID) == 9
    assert {len(names) for names in trials.GRID.values()} == {5, 6, 7, 8}
    assert len(set(map(frozenset, trials.GRID.values()))) == 9
    assert all({"physics_residual_learner", "differentiable_physics",
                "conditional_state_transition"} <= set(names) for names in trials.GRID.values())
    assert trials.SPACES["E"] == trials.SPACES["D"]


def test_inner_fold_health_excludes_held_and_builds_exact_topologies():
    groups, hashes = run.load(run.TRAIN_IDS)
    plans = run.select(groups)
    held = run.TRAIN_IDS[0]
    fold, inputs, labels = run.pool(groups, plans, held)
    assert len(hashes) == 192 and len(labels) == 160
    assert fold["reference"]["healthy_cycles"] == 80
    assert held not in fold["reference"]["devices"]
    assert set(fold["plan"]["group_train_sha256"]) == set(groups) - {held}
    groups[held][0][:, :, 2] += 10
    assert run.pool(groups, plans, held)[0] == fold
    for name, expected in trials.GRID.items():
        raw, n = trials.build("D", name, fold)
        cal, m = trials.build("E", name, fold)
        assert n == m <= 4096
        assert {b["component_id"] for b in raw.topology["branches"]} == set(expected)
        assert not torch.equal(raw.mean, cal.mean)
    assert not torch.equal(inputs["raw"], inputs["calibrated"])
    with pytest.raises(ValueError):
        trials.build("B", next(iter(trials.GRID)), fold)


def test_duplicate_cycles_abort(monkeypatch):
    example = run.device(run.TRAIN_IDS[0])
    monkeypatch.setattr(run, "device", lambda _: example)
    with pytest.raises(ValueError, match="DUPLICATE"):
        run.load(run.TRAIN_IDS)
    _, hashes = run.load(run.TRAIN_IDS[:1])
    with pytest.raises(ValueError, match="DUPLICATE"):
        run.load(run.VALIDATION_IDS[:1], hashes)


def test_health_rule_uses_only_active_tail():
    raw = np.zeros((2, 16, 5), dtype=np.float32)
    raw[:, 1:11, 4] = 1
    raw[:, :, 2] = 3.
    raw[:, 5:11, 2] += .5
    raw[:, 11:, 2] += 10
    raw[1, 5:11, 2] += .5
    threshold = {"reference_interval_95_k": [-.5, .5]}
    result = trials.rule("unit", (raw, np.array([0, 1])), threshold)
    assert result["pred"] == [0, 1] and result["macro_f1"] == 1


def test_frozen_replay_uses_every_weight_without_real_holdouts(monkeypatch, tmp_path):
    original = run.device
    reads, fits = [], []

    def substitute(name):
        reads.append(name)
        if name in run.TRAIN_IDS:
            return original(name)
        x, y = original(run.TRAIN_IDS[run.VALIDATION_IDS.index(name)])
        x[:, :, 2] += np.float32(.035)
        return x, y

    def untrained(arm, name, fold, inputs, y, seed):
        fits.append((arm, len(y)))
        model, n = run.build(arm, name, fold)
        return model.eval(), dict(candidate=name, seed=seed, steps=32, parameters=n)

    monkeypatch.setattr(run, "device", substitute)
    monkeypatch.setattr(run, "fit", untrained)
    frozen = tmp_path / "train"
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        anchor = run.freeze(frozen)
        assert reads == list(run.TRAIN_IDS)
        assert [n for _, n in fits] == [160] * 486 + [192] * 18
        with pytest.raises(FileExistsError):
            run.freeze(frozen)
        data = read_json(frozen / "study.json")
        assert data["selection"]["selected"]["M"] == data["selection"]["selected"]["D"]
        changed = deepcopy(data["trials"])
        changed["E"]["all_both"].pop()
        with pytest.raises(ValueError, match="INCOMPLETE"):
            trials.select_trials(changed, run.TRAIN_IDS)
        monkeypatch.setattr(run, "fit", lambda *args: pytest.fail("unexpected refit"))
        reads.clear()
        with pytest.raises(ValueError, match="EXPECTED_DIGEST"):
            run.evaluate(frozen, tmp_path / "wrong", "0" * 64)
        assert reads == []
        result = tmp_path / "held"
        run.evaluate(frozen, result, anchor)
        assert reads == list(run.TRAIN_IDS + run.VALIDATION_IDS)
        record = read_json(result / "validation.json")
        assert record["fit_count"] == 0 and record["frozen_sha256"] == anchor
        assert set(record["strata"]) == {"offset", "noise", "load"}
        assert len(record["predictions"]["H"]) == 6
        assert all("seed" not in r for r in record["predictions"]["H"])
        assert all(len(record["predictions"][a]) == 18 for a in trials.ARMS)
        assert record["supported"] == all(record["comparisons"][k]["supported"]
                                          for k in ("E_minus_B", "E_minus_D"))
        assert len(record["comparisons"]["M_minus_D"]["pairs"]) == 18

        reads.clear()
        path = frozen / "E-43.pt"
        state = torch.load(path, weights_only=True)
        state["mean"] += 0.5
        torch.save(state, path)
        with pytest.raises(ValueError, match="INTEGRITY_FAILURE"):
            run.evaluate(frozen, tmp_path / "damaged", anchor)
        assert not reads
        seal(frozen, run._FILES)
        with pytest.raises(ValueError, match="FROZEN_TRANSFORM"):
            run.evaluate(frozen, tmp_path / "bad", run.sha_file(frozen / "manifest.json"))
        assert not set(reads).intersection(run.VALIDATION_IDS)

        data["folds"][run.TRAIN_IDS[0]]["reference"] = data["final"]["reference"]
        write_json(frozen / "study.json", data)
        seal(frozen, run._FILES)
        with pytest.raises(ValueError, match="FROZEN_FOLD"):
            run.evaluate(frozen, tmp_path / "leak", run.sha_file(frozen / "manifest.json"))
        assert not set(reads).intersection(run.VALIDATION_IDS)
    finally:
        torch.set_num_threads(threads)
