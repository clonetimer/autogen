"""Architecture search and supervised transfer must respect the same fleet boundaries."""
from __future__ import annotations

from contextlib import closing
import json
import shutil
import sqlite3

import pytest

torch = pytest.importorskip("torch")

from phm_design.industrial import ModelRegistry, design_project
from phm_design.industrial import neural_search, neural_audit
from phm_design.industrial.__main__ import main
from phm_design.industrial.waveform import fit_options
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.json_io import read_json
from scripts.run_industrial_transfer import run_demo


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    root = tmp_path_factory.mktemp("waveform") / "trial"
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        run_demo(root)
        yield root
    finally:
        torch.set_num_threads(threads)


def clone(experiment, tmp_path):
    return ModelRegistry(shutil.copyfile(experiment / "fleet.db", tmp_path / "offline.db"))


def test_full_update_restores_parent_and_rejects_corrupt_labels(experiment):
    base, new, bad = [read_json(experiment / f"{n}.json") for n in ("base", "next", "bad")]
    assert base["decision"] == new["decision"] == "ACTIVE"
    assert new["revision"] == 2 and new["parent"] == base["version"]
    assert bad["decision"] == "REJECTED" and bad["active"] == new["version"]
    assert bad["transfer_audit"]["reasons"]
    assert set(bad["transfer_audit"]["reasons"]) <= set(bad["gate"]["reasons"])
    assert base["diagnostic_fit_calls"] == 25 and new["diagnostic_fit_calls"] == 16
    old, fitted = base["neural"]["model"], new["neural"]["model"]
    assert new["neural"]["study"]["selected_strategy"] == "frozen"
    assert old["encoder_sha256"] == fitted["encoder_sha256"]
    assert old["weight_sha256"] == fitted["parent_weight_sha256"] != fitted["weight_sha256"]
    assert fitted["trainable_parameters"] < old["trainable_parameters"]
    assert new["transfer_audit"]["held_sha256"] == new["candidate"]["held_sha256"]
    assert {item["target"]["records"] for item in new["transfer_audit"]["controls"].values()} == {24}
    for name in ("single_window_health", "model"):
        assert new["gate"]["aggregate"][name]["delta"] == {
            "records": 24, "recall": 0., "false_alarm": 0.}
    assert "weights" not in json.dumps(new)
    assert read_json(experiment / "screen.json")["reference_status"] == "NEEDS_DATA"
    assert read_json(experiment / "events.json")["detected_events"] == 1


def test_design_without_protected_data_matches_registered_search(experiment, tmp_path):
    project = tmp_path / "trainonly"
    project.mkdir()
    for name in ("equipment", "monitor", "trial", "train"):
        shutil.copyfile(experiment / f"fleet/base/{name}.json", project / f"{name}.json")
    shutil.copytree(experiment / "fleet/base/train", project / "train")
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    dest = tmp_path / "design.json"
    assert main(["design", "--project", str(project), "--neural-config", str(config),
                 "--output", str(dest)]) == 0
    report = read_json(dest)
    assert report["selection_sha256"] == read_json(experiment / "base.json")["selection_sha256"]
    assert report["scope"] == "TRAIN_ONLY" and report["diagnosis"][0]["provider"] == "torch"
    assert report["effective_trials"] == 6
    assert report["neural"]["study"]["selected_spec"]["family"] == "cnn1d"


def test_no_retraining_on_restart_replay_rollback_or_screen(experiment, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Restoring a version tried to train")

    monkeypatch.setattr(neural_search, "fit_network", fail)
    db = clone(experiment, tmp_path)
    active = db.status()["active"]
    run = read_json(experiment / "fleet/next/run.json")
    data = experiment / "fleet/next/observations.csv"
    actual = db.replay(run, data, expected_active=active, embargo_seconds=3600)
    assert actual == read_json(experiment / "replay.json")
    with pytest.raises(ContractRejected, match="GATE_REJECTED"):
        db.activate(read_json(experiment / "bad.json")["version"])
    db.rollback(expected_active=active)
    assert db.status()["active"] == read_json(experiment / "base.json")["version"]
    assert db.review(active)["decision"] == "INACTIVE"
    # A rejected or rolled-back asset cannot be presented as never previously seen.
    with pytest.raises(ContractRejected, match="SCREEN_DEVICE_ALREADY_SEEN"):
        db.screen(run, data)
    monkeypatch.undo()  # New proposals may train before validating historical role separation.
    with pytest.raises(ContractRejected, match="HISTORICAL_"):
        db.update(experiment / "next-incoming")


def test_control_regression_alone_vetoes_activation(experiment, tmp_path, monkeypatch):
    config = experiment / "neural.json"
    dest, path = tmp_path / "base.json", tmp_path / "new.db"
    assert main(["register", "--project", str(experiment / "fleet/base"),
                 "--registry", str(path), "--policy", str(experiment / "fleet/policy.json"),
                 "--neural-config", str(config), "--output", str(dest)]) == 0
    db = ModelRegistry(path)
    pending = read_json(dest)
    assert pending["decision"] == "PENDING" and db.status()["active"] is None
    db.activate(pending["version"])
    audit = neural_audit.audit_controls
    reason = "target/transfer/scratch/RECALL_REGRESSION"

    def veto(*args, **kwargs):
        results = audit(*args, **kwargs)
        assert results["passed"]
        return {**results, "passed": False, "reasons": [reason]}

    monkeypatch.setattr(neural_audit, "audit_controls", veto)
    out = tmp_path / "new.json"
    assert main(["update", "--incoming", str(experiment / "next-incoming"),
                 "--registry", str(path), "--activate-if-passed", "--output", str(out)]) == 3
    rejected = read_json(out)
    assert rejected["gate"]["reasons"] == [reason] and not rejected["gate"]["passed"]
    assert rejected["selection_sha256"] == read_json(experiment / "next.json")["selection_sha256"]
    assert db.status()["active"] == pending["version"]


def test_stored_parameter_corruption_fails_closed(experiment, tmp_path):
    db = clone(experiment, tmp_path)
    version = db.status()["active"]
    with closing(sqlite3.connect(db.path)) as conn:
        doc = json.loads(conn.execute("select body from versions where version=?", (version,)).fetchone()[0])
        doc["network"]["center"][0] += 1
        conn.execute("update versions set body=? where version=?", (json.dumps(doc), version))
        conn.commit()
    with pytest.raises(ContractRejected, match="CORRUPT_VERSION"):
        db.status()


@pytest.mark.parametrize("config", [
    [], {"widths": [2, 2]}, {"kernels": [2]}, {"kernels": []}, {"widths": [True]},
    {"max_candidates": 0}, {"steps": True}, {"transfer_steps": 0}, {"steps": 1001},
    {"learning_rate": float("nan")}, {"max_parameters": 100001}, {"learn_rate": 1},
])
def test_config_rejected_before_data(config):
    with pytest.raises(ContractRejected, match="NEURAL_CONFIG"):
        design_project("does-not-exist", neural=config)


def test_no_silent_fallback(experiment, tmp_path):
    with pytest.raises(ContractRejected, match="NEURAL_BACKEND_CONFLICT"):
        fit_options("torch_like", {})
    dest, config = tmp_path / "out.json", tmp_path / "config.json"
    config.write_text("null", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["design", "--project", str(experiment / "fleet/base"),
              "--neural-config", str(config), "--output", str(dest)])
    assert not dest.exists()
