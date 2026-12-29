"""The exploratory probe must be separate from validation and model updates."""
from collections import Counter
import json
import shutil

import pytest

torch = pytest.importorskip("torch")

from scripts import probe_industrial_transfer as probe


def test_only_target_train_peers_used_and_gains_never_retrain(monkeypatch, tmp_path):
    def train_only_fixture(fleet):
        generate(fleet)
        shutil.rmtree(fleet / "bad")
        for name in ("base", "next"):
            for p in (fleet / name).iterdir():
                if p.name not in {"equipment.json", "trial.json", "monitor.json", "train.json", "train"}:
                    shutil.rmtree(p) if p.is_dir() else p.unlink()

    def track_fit(spec, x, y, trial, **kwargs):
        assert len(x) == 8 and Counter(y) == {0: 4, 1: 4}
        assert kwargs["freeze_encoder"] == (kwargs["initial"] is not None)
        fits.append((kwargs["steps"], kwargs["freeze_encoder"]))
        return fit(spec, x, y, trial, **kwargs)

    def track_predict(artifact):
        predict = load(artifact)
        batches = []
        groups.append(batches)

        def check(samples):
            batches.append(samples)
            return predict(samples)
        return check

    generate, fit, load = probe.make_transfer, probe.timed_fit, probe.load_predictor
    fits, groups = [], []
    monkeypatch.setattr(probe, "make_transfer", train_only_fixture)
    monkeypatch.setattr(probe, "timed_fit", track_fit)
    monkeypatch.setattr(probe, "load_predictor", track_predict)
    monkeypatch.setattr(probe, "SEEDS", (2026,))
    path = tmp_path / "probe.json"
    threads = torch.get_num_threads()
    try:
        assert probe.main(["--out", str(path)]) == 0
    finally:
        torch.set_num_threads(threads)
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["scope"] == "TRAIN_ONLY" and result["synthetic"] and result["exploratory"]
    assert not any(result[k] for k in ("production_approved", "independent_validation", "used_for_selection"))
    run, = result["runs"]
    assert run["diagnostic_fits"] == 49 <= run["diagnostic_fit_limit"]
    assert run["target_diagnostic_fits"] == len(fits) == 24
    assert Counter(fits) == {(n, f): 3 for n in (1, 3, 10, 32) for f in (True, False)}
    assert len(groups) == 27
    for original, half, double in groups:
        assert len(original) == 4
        assert half == [[[v * 0.5 for v in row] for row in w] for w in original]
        assert double == [[[v * 2 for v in row] for row in w] for w in original]
    assert len(result["summary"]) == len(run["rows"]) == 27
    for row in run["rows"]:
        assert len(row["folds"]) == 3
        for fold in row["folds"]:
            assert fold["physical_id"] not in fold["target_fit_devices"]
            assert fold["target_fit_windows"] == (8 if row["steps"] else 0)
            if not row["steps"]:
                assert fold["artifact_sha256"] == run["source_artifact_sha256"]


def test_summary_reports_mean_and_range_per_condition():
    runs = [{"rows": [{"strategy": "scratch", "steps": 1, "gain": g,
                       "macro_balanced_accuracy": score, "worst_endpoint": score / 2}
                      for g in (1, 0.5)]} for score in (0.25, 0.75, 0.5)]
    summary = probe._summary(runs)
    assert [r["gain"] for r in summary] == [1, 0.5]
    assert summary[0]["macro_balanced_accuracy"] == {"min": 0.25, "max": 0.75, "mean": 0.5}
    assert summary[1]["worst_endpoint"] == {"min": 0.125, "max": 0.375, "mean": 0.25}


def test_no_overwrite_or_training_when_destination_exists(tmp_path, monkeypatch):
    path = tmp_path / "existing.json"
    path.write_bytes(b"keep")
    monkeypatch.setattr(probe, "probe", lambda: pytest.fail("unexpected fitting"))
    with pytest.raises(SystemExit) as failure:
        probe.main(["--out", str(path)])
    assert failure.value.code == 2 and path.read_bytes() == b"keep"
