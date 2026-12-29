"""P4 invariants. Never generate a real VALIDATION cycle in the test suite."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from phm_design.io import seal
from scripts import run_mechanism_study as study
from scripts.mechanism_trials import DATA, DROPS, FULL, SEEDS, metrics, rank, summarize, compare


def test_candidate_counts_and_serial_ablations():
    assert len(DATA) == len(DROPS) == 9
    assert DROPS[FULL] == ()
    assert DROPS["drop_differentiable_physics"] == (
        "differentiable_physics", "physics_residual_learner")
    assert DROPS["drop_physics_residual_learner"] == ("physics_residual_learner",)
    assert all(len(v) == 1 for k, v in DROPS.items()
               if k not in (FULL, "drop_differentiable_physics"))


def test_fold_excludes_each_held_device_from_both_plan_and_transform():
    groups, fingerprints = study.load_devices(study.TRAIN_IDS)
    assert len(set(fingerprints)) == 96
    plans = study.select(groups)
    for held in groups:
        fold, x, y = study.pool(groups, plans, held)
        assert x.shape == (72, 16, 5) and y.shape == (72,)
        assert set(fold["plan"]["group_plan_sha256"]) == set(groups) - {held}
        train = np.concatenate([v[0] for k, v in groups.items() if k != held])
        np.testing.assert_allclose(fold["mean"], train.mean((0, 1), dtype=np.float64), rtol=1e-6)
        np.testing.assert_allclose(fold["scale"], train.std((0, 1), dtype=np.float64), rtol=1e-6)


def test_duplicate_waveforms_block_even_under_other_ids(monkeypatch):
    x, y = study.device(study.TRAIN_IDS[0])
    monkeypatch.setattr(study, "device", lambda name: (x, y))
    with pytest.raises(ValueError, match="DUPLICATE_CYCLE"):
        study.load_devices(study.TRAIN_IDS)
    _, seen = study.load_devices(study.TRAIN_IDS[:1])
    with pytest.raises(ValueError, match="DUPLICATE_CYCLE"):
        study.load_devices(study.VALIDATION_IDS, seen)


def test_binary_scoring_and_complete_pairs():
    scores = metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert [scores[k] for k in ("tn", "fp", "fn", "tp")] == [1, 1, 0, 2]
    assert scores["recall"] == 1 and scores["far"] == 0.5
    assert scores["macro_f1"] == pytest.approx((2/3 + 4/5) / 2)
    rows = [dict(device=d, seed=s, parameters=12, **scores)
            for d in ("one", "two") for s in SEEDS]
    summary = summarize(rows, ("one", "two"))
    assert summary["worst_device_f1"] == pytest.approx(scores["macro_f1"])
    with pytest.raises(ValueError, match="INCOMPLETE"):
        summarize(rows[:-1] + rows[:1], ("one", "two"))


def test_ranking_and_no_tradeoff_gate():
    reference = dict(macro_f1=.8, worst_device_f1=.7, recall=.8, far=.2, parameters=50)
    assert rank({"b": reference, "c": dict(reference, parameters=70),
                 "a": reference, "d": dict(reference, worst_device_f1=.71)}) == ["d", "a", "b", "c"]
    assert not compare(reference, reference)["supported"]
    improved = dict(reference, macro_f1=.81)
    assert compare(improved, reference)["supported"]
    for change in [dict(recall=.79), dict(far=.21), dict(worst_device_f1=.69)]:
        assert not compare({**improved, **change}, reference)["supported"]


def test_exact_tie_is_not_an_improvement():
    def summary(counts):
        y = [0] * 12 + [1] * 12
        rows = []
        for s, (tn, tp) in zip(SEEDS, counts):
            pred = [0] * tn + [1] * (12 - tn + tp) + [0] * (12 - tp)
            rows.append(dict(device="bench", seed=s, parameters=20, **metrics(y, pred)))
        return summarize(rows, ("bench",))

    d = summary([(0, 12), (9, 10), (11, 12)])
    b = summary([(0, 12), (10, 11), (10, 11)])
    assert d["macro_f1"] == b["macro_f1"] == 3593 / 5175
    assert not compare(d, b)["supported"]


def test_reject_incomplete_or_changed_freeze_before_access(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "device", lambda name: pytest.fail("premature device access"))
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "study.json").write_text("{}")
    seal(frozen, ["study.json"])
    with pytest.raises(ValueError, match="EXPECTED_DIGEST"):
        study.evaluate(frozen, tmp_path / "out", "0" * 64)
    with pytest.raises(ValueError, match="INCOMPLETE_FREEZE"):
        study.evaluate(frozen, tmp_path / "out")
    (frozen / "study.json").write_text("edited")
    with pytest.raises(ValueError, match="INTEGRITY_FAILURE"):
        study.evaluate(frozen, tmp_path / "out")


def test_train_only_freeze_and_prediction_only_replay(tmp_path, monkeypatch):
    # Build real networks with untrained weights to exercise the two commands
    # cheaply. The smoke devices below never use the official holdout generator.
    calls, seen = [], []
    generator = study.device

    def smoke_device(name):
        seen.append(name)
        if name in study.TRAIN_IDS:
            return generator(name)
        i = study.VALIDATION_IDS.index(name)
        x, y = generator(study.TRAIN_IDS[i])
        x[:, :, 2] += np.float32(.03)
        return x, y

    def untrained(name, fold, x, y, seed):
        calls.append((name, seed, len(x)))
        model, count = study.build(name, fold)
        return model.eval(), dict(candidate=name, parameters=count, seed=seed)

    monkeypatch.setattr(study, "device", smoke_device)
    monkeypatch.setattr(study, "fit", untrained)
    frozen = tmp_path / "train"
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        anchor = study.freeze(frozen)
        assert tuple(seen) == study.TRAIN_IDS
        assert [n for _, _, n in calls] == [72] * 216 + [96] * 12
        monkeypatch.setattr(study, "fit", lambda *a: pytest.fail("training during evaluation"))
        monkeypatch.setattr(study, "select", lambda *a: pytest.fail("selection during evaluation"))
        with pytest.raises(FileExistsError):
            study.freeze(frozen)
        out = tmp_path / "holdout"
        study.evaluate(frozen, out, anchor)
        assert tuple(seen) == study.TRAIN_IDS + study.VALIDATION_IDS
        result = study.read_json(out / "validation.json")
        assert result["frozen_sha256"] == anchor and result["fit_count"] == 0
        assert len(result["D_minus_B"]["pairs"]) == 9
        assert sum(len(rows) for rows in result["predictions"].values()) == 36
        # Even a resealed archive must agree with the frozen TRAIN transform.
        name = frozen / "D-43.pt"
        state = torch.load(name, weights_only=True)
        state["mean"] += 1
        torch.save(state, name)
        seal(frozen, study._FILES)
        seen.clear()
        with pytest.raises(ValueError, match="FROZEN_TRANSFORM"):
            study.evaluate(frozen, tmp_path / "bad")
        assert not seen
    finally:
        torch.set_num_threads(threads)
