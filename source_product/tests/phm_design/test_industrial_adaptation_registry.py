"""End-to-end tests for label-free sidecars, snapshot isolation and model routing."""
from contextlib import closing
from hashlib import sha256
import json
import shutil
import sqlite3

import pytest

torch = pytest.importorskip("torch")

from examples.industrial_phm.make_adaptation import make_adaptation
from phm_design.industrial import ModelRegistry, write_increment
from phm_design.industrial import adaptation, neural_search
from phm_design.industrial.__main__ import main
from phm_design.industrial.neural_fit import load_predictor
from phm_design.industrial.telemetry import load_records
from phm_design.industrial.waveform import fit_options
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.json_io import read_json
from scripts.run_industrial_adaptation import CONFIG


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def snapshot(db, version):
    with closing(sqlite3.connect(db.path)) as conn:
        return json.loads(conn.execute("SELECT body FROM versions WHERE version=?",
                                       (version,)).fetchone()[0])


@pytest.fixture(scope="module")
def fleet(tmp_path_factory):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        root = tmp_path_factory.mktemp("adaptation")
        path = root / "fleet"
        make_adaptation(path)
        for name in ("base", "next", "bad"):
            card = path / name / "trial.json"
            data = read_json(card)
            data["budget"]["seed"] = 2027
            write(card, data)
        for older, newer in [("base", "next"), ("next", "bad")]:
            write_increment(path / older, path / newer, root / newer)
        db = ModelRegistry(root / "working.db")
        base = db.register(path / "base", policy=read_json(path / "policy.json"),
                           neural=CONFIG, activate_if_passed=True)
        shutil.copyfile(db.path, root / "initial.db")
        assert main(["update", "--incoming", str(root / "next"), "--expected-active",
                     base["version"], "--registry", str(db.path), "--unlabeled",
                     str(path / "next-unlabeled"), "--output", str(root / "next.json")]) == 0
        nxt = read_json(root / "next.json")
        assert nxt["decision"] == "PENDING" and db.status()["active"] == base["version"]
        db.activate(nxt["version"])
        bad = db.update(root / "bad", unlabeled=path / "bad-unlabeled", activate_if_passed=True)
        yield root, base, nxt, bad
    finally:
        torch.set_num_threads(previous)


def test_unlabeled_adaptation_is_scoped_paired_and_gated(fleet):
    root, base, nxt, bad = fleet
    db = ModelRegistry(root / "working.db")
    study = nxt["neural"]["study"]
    assert study["actual_fit_calls"] == 44
    assert study["unlabeled"]["windows"] == 48 and study["target_windows"] == 12
    assert study["selected_strategy"] == "aligned"
    assert nxt["neural"]["model"]["update"]["steps"] == 0
    assert nxt["neural"]["model"]["weight_sha256"] == base["neural"]["model"]["weight_sha256"]
    route = nxt["neural"]["model"]["routing"]
    assert route["fallback"] == base["neural"]["model"]["artifact_sha256"]
    assert route["overrides"] == {"high_load": study["selected_artifact_sha256"]}
    assert route["fallback"] != route["overrides"]["high_load"]
    audit = nxt["transfer_audit"]
    assert audit["legacy_versions_without_wave_hashes"] == 0
    assert audit["comparisons"]["source_only"]["balanced_accuracy_delta"] > 0
    assert audit["comparisons"]["aligned"]["balanced_accuracy_delta"] == 0
    assert len(audit["controls"]) == 10 and audit["passed"]
    for result in audit["controls"].values():
        assert result["other"] == audit["controls"]["source_only"]["other"]
    assert nxt["gate"]["aggregate"]["model"]["delta"] == {
        "records": 36, "recall": 0, "false_alarm": 0}
    assert bad["decision"] == "REJECTED" and db.status()["active"] == nxt["version"]
    assert bad["neural"]["study"]["parent_artifact_sha256"] == route["overrides"]["high_load"]
    assert any("/aligned/" in message for message in bad["gate"]["reasons"])
    assert "weights" not in json.dumps(nxt)
    assert len(snapshot(db, base["version"])["protected_waves"]) == 48 + 40 + 36
    assert len(snapshot(db, nxt["version"])["auxiliary"]["records"]) == 48


def test_routes_round_trip_without_refitting_or_original_files(fleet, tmp_path, monkeypatch):
    root, base, nxt, _ = fleet
    db = ModelRegistry(shutil.copyfile(root / "working.db", tmp_path / "only.db"))

    def prohibit(*a, **kw):
        pytest.fail("version reload attempted to fit a model")

    monkeypatch.setattr(adaptation, "adapt_network", prohibit)
    monkeypatch.setattr(neural_search, "fit_network", prohibit)
    model, *_ = db._load_active(nxt["version"])
    parent = snapshot(db, base["version"])["network"]
    selected = snapshot(db, nxt["version"])["routes"]["overrides"]["high_load"]
    # Use the held high-load signals where scaling changes the result.
    # White noise can yield identical labels from both classifiers.
    case = root / "fleet/next"
    rows = [r for r in read_json(case / "audit.json")["records"]
            if r["role"] == "VALIDATION" and r["environment_id"] == "high_load"]
    windows = load_records(case / "validation", rows, **model._params)
    samples = [w.values for w in windows.values()]
    src, adapted = load_predictor(parent)(samples), load_predictor(selected)(samples)
    assert src != adapted
    monitor = model._predictors[None]
    for env, truth in (("rated", src), ("high_load", adapted)):
        predictions = monitor.predict(samples, env)
        assert [int(v["predicted_label"] != "NORMAL") for v in predictions] == truth
    run = root / "fleet/next"
    report = db.replay(read_json(run / "run.json"), run / "observations.csv", embargo_seconds=3600)
    assert report["active_version"] == nxt["version"]
    assert db.rollback(expected_active=nxt["version"])["active"] == base["version"]


def copy_values(source, dest):
    """Rewrite a window at a different acquisition time, preserving the destination clock."""
    clock, stolen = [p.read_text().splitlines() for p in (dest, source)]
    rows = [a.split(",")[0] + "," + b.split(",", 1)[1] for a, b in zip(clock, stolen, strict=True)]
    dest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return sha256(dest.read_bytes()).hexdigest()


@pytest.mark.parametrize("source", ["base/validation", "next/train", "next/calibration",
                                     "next/validation"])
def test_auxiliary_rejects_retimed_protected_windows_without_commit(fleet, tmp_path, source):
    root, base, _, _ = fleet
    db = ModelRegistry(shutil.copyfile(root / "initial.db", tmp_path / "test.db"))
    directory = tmp_path / "sidecar"
    shutil.copytree(root / "fleet/next-unlabeled", directory)
    path = directory / "unlabeled.json"
    card = read_json(path)
    row = card["records"][0]
    row["source_sha256"] = copy_values(next((root / "fleet" / source).glob("*.csv")),
                                      directory / "unlabeled" / (row["record_id"] + ".csv"))
    write(path, card)
    with pytest.raises(ContractRejected, match="UNLABELED_WAVEFORM_REUSED"):
        db.update(root / "next", unlabeled=directory, activate_if_passed=True)
    assert db.status()["active"] == base["version"] and len(db.status()["versions"]) == 1


def test_auxiliary_isolation_survives_rejection_and_rollback(fleet, tmp_path):
    root, _, nxt, bad = fleet
    db = ModelRegistry(shutil.copyfile(root / "working.db", tmp_path / "rollback.db"))
    db.rollback(expected_active=nxt["version"])
    for batch in ("next", "bad"):
        dest = tmp_path / (batch + ".csv")
        shutil.copyfile(next((root / "fleet/next/validation").glob("*.csv")), dest)
        src = next((root / "fleet" / (batch + "-unlabeled") / "unlabeled").glob("*.csv"))
        run = read_json(root / "fleet/next/run.json")
        run.update(physical_id="separate_device", session_id="fresh", source_sha256=copy_values(src, dest))
        with pytest.raises(ContractRejected, match="UNLABELED_WAVEFORM_REUSED"):
            db.screen(run, dest)
    with pytest.raises(ContractRejected, match="GATE_REJECTED"):
        db.activate(bad["version"])


def test_no_silent_fallback_when_auxiliary_is_malformed(fleet, tmp_path):
    root, base, _, _ = fleet
    db = ModelRegistry(shutil.copyfile(root / "initial.db", tmp_path / "test.db"))
    dest = tmp_path / "missing.json"
    with pytest.raises(SystemExit) as err:
        main(["update", "--registry", str(db.path), "--incoming", str(root / "next"),
              "--unlabeled", str(tmp_path), "--output", str(dest)])
    assert err.value.code == 2 and not dest.exists() and db.status()["active"] == base["version"]


def test_spectral_flag_is_an_explicit_opt_in():
    assert fit_options(None, {"spectral_fusion": False}) == fit_options(None, {})
    with pytest.raises(ContractRejected, match="NEURAL_CONFIG_FUSION"):
        fit_options(None, {"spectral_fusion": 1})
