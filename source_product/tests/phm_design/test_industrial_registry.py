"""Offline acceptance must survive restarts, adverse batches and failed writes."""
from hashlib import sha256
import json
import shutil
import sqlite3

import pytest

from examples.industrial_phm.make_fleet import make_fleet
from phm_design.industrial import ModelRegistry, design_project, fit_project, write_increment
from phm_design.industrial.__main__ import main
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.json_io import read_json
from scripts.render_industrial_update import render


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture(scope="module")
def examples(tmp_path_factory):
    root = tmp_path_factory.mktemp("cases") / "fleet"
    make_fleet(root)
    for previous, after in (("base", "next"), ("next", "bad")):
        write_increment(root / previous, root / after, root / (after + "-incoming"))
    registry = ModelRegistry(root / "original.db")
    initial = registry.register(root / "base", policy=read_json(root / "policy.json"),
                                activate_if_passed=True)
    assert initial["decision"] == "ACTIVE"
    shutil.copyfile(registry.path, root / "parent.db")
    update = registry.update(root / "next-incoming", expected_active=initial["version"],
                             activate_if_passed=True)
    bad = registry.update(root / "bad-incoming", activate_if_passed=True)
    return root, initial, update, bad


def clone(root, tmp, name="original.db"):
    return ModelRegistry(shutil.copyfile(root / name, tmp / "models.db"))


def test_registry_two_heads_paired_and_adverse_labels(examples):
    root, initial, update, bad = examples
    assert initial["health_design"]["status"] == "RANKED"
    assert initial["diagnosis"][0]["selection_objective"] == "MAXIMIN_RECALL_SPECIFICITY"
    assert initial["diagnostic_fit_calls"] == 25
    assert update["training"] == {"records": 42, "devices": 7, "calibration_records": 80}
    assert update["diagnostic_fit_calls"] == 43 and update["health_selection_fit_calls"] == 14
    assert update["active"] == update["version"] and initial["active"] == update["parent"]
    assert update["intake"]["added_records"]["TRAIN"] == 18
    assert update["incumbent"]["held_sha256"] == update["candidate"]["held_sha256"]
    for endpoint in ("model", "single_window_health"):
        before = update["incumbent"]["aggregate"][endpoint]
        after = update["candidate"]["aggregate"][endpoint]
        assert before["coverage"] == .5 and after["coverage"] == 1
        assert after["tp"] == 12 and after["fp"] == 0
        assert update["gate"]["aggregate"][endpoint]["delta"] == {
            "records": 12, "recall": 0, "false_alarm": 0}
    assert bad["decision"] == "REJECTED" and bad["active"] == update["version"]
    assert any("RECALL_REGRESSION" in x for x in bad["gate"]["reasons"])
    assert bad["candidate"]["aggregate"]["model"]["tp"] < 12
    assert bad["candidate"]["aggregate"]["single_window_health"]["tp"] < 12
    assert ModelRegistry(root / "original.db").review(bad["version"]) == bad
    assert "未通过" in render([initial, update, bad])


def test_train_only_design_has_independent_objective_without_access_to_audit(tmp_path, examples):
    root, initial, _, _ = examples
    d = tmp_path / "design"
    shutil.copytree(root / "base", d, ignore=shutil.ignore_patterns(
        "audit.json", "validation", "calibration*", "run.json", "*.csv.bak", "event-truth.json"))
    ordinary = fit_project(d)
    model, summary = design_project(d)
    assert summary["scope"] == "TRAIN_ONLY" and not summary["independent_validation"]
    assert summary["selection_sha256"] == initial["selection_sha256"]
    assert model.receipt["design_sha256"] != ordinary.receipt["design_sha256"]
    assert summary["diagnostic_fit_calls"] == ordinary.receipt["total_estimator_fit_calls"]
    assert "calibration" not in model.receipt
    assert main(["design", "--project", str(d), "--output", str(d / "design.json")]) == 0
    assert read_json(d / "design.json") == summary


def test_register_pending_then_manual_approval_and_rollback(examples, tmp_path):
    root, initial, update, _ = examples
    reg = ModelRegistry(tmp_path / "local.db")
    policy = read_json(root / "policy.json")
    a = reg.register(root / "base", policy=policy)
    assert a["version"] == initial["version"] and a["decision"] == "PENDING"
    assert reg.status()["active"] is None
    with pytest.raises(ContractRejected, match="NO_ACTIVE"):
        reg.update(root / "next-incoming")
    assert reg.activate(a["version"])["active"] == a["version"]
    with pytest.raises(ContractRejected, match="ALREADY_ACTIVE"):
        reg.register(root / "base", policy=policy)
    with pytest.raises(ContractRejected, match="NO_PREVIOUS"):
        reg.rollback(expected_active=a["version"])
    with pytest.raises(ContractRejected, match="ACTIVE_CHANGED"):
        reg.update(root / "next-incoming", expected_active="f"*64)
    b = reg.update(root / "next-incoming")
    assert b["version"] == update["version"] and b["active"] == a["version"]
    reg.activate(b["version"])
    with pytest.raises(ContractRejected, match="ACTIVE_CHANGED"):
        reg.rollback(expected_active=a["version"])
    reg.rollback(expected_active=b["version"])
    # Even when the parent matches again, an earlier approval cannot be replayed.
    with pytest.raises(ContractRejected, match="STALE_REVIEW"):
        reg.activate(b["version"])
    status = reg.status()
    assert status["revision"] == 3 and status["active"] == a["version"]
    assert "已停用" in render([reg.review(b["version"])])


def test_restart_replay_does_not_need_external_training_or_labels(examples, tmp_path):
    root, base, update, bad = examples
    reg = clone(root, tmp_path)
    run, path = read_json(root / "next/run.json"), root / "next/observations.csv"
    data = reg.replay(run, path, embargo_seconds=3600, expected_active=update["version"])
    assert data["active_version"] == update["version"]
    assert data["fit"]["design_sha256"] == update["design_sha256"]
    assert not data["independent_validation"] and data["scope"] == "KNOWN_DEVICE_FUTURE_ONLY"
    assert [e["window"] for e in data["events"]] == [7, 10]
    with pytest.raises(ContractRejected, match="ACTIVE_CHANGED"):
        reg.replay(run, path, embargo_seconds=3600, expected_active=base["version"])
    with pytest.raises(ContractRejected, match="GATE_REJECTED"):
        reg.activate(bad["version"])
    with sqlite3.connect(reg.path) as db:
        # 69 TRAIN + 80 CAL, each stored just once. No raw validation samples.
        assert db.execute("select count(*) from signals").fetchone() == (149,)
    reg.rollback(expected_active=update["version"])
    with pytest.raises(ContractRejected, match="UNKNOWN_TRAIN_DEVICE"):
        reg.replay(run, path, embargo_seconds=3600)


@pytest.mark.parametrize("change", ["role", "labels", "held_to_train", "reused_validation",
                                    "signal_reencoded"])
def test_disjoint_roles_also_cover_rejected_versions(examples, tmp_path, change):
    root, _, active, _ = examples
    reg = clone(root, tmp_path)
    before = reg.status()
    d = tmp_path / "increment"
    shutil.copytree(root / "bad-incoming", d)
    path = d / "increment.json"
    inc = read_json(path)
    row = inc["records"][0]
    if change == "role":
        # A calibration device of the rolled-back branch cannot become TRAIN,
        # even after rollback to a model that never saw that device.
        reg.rollback(expected_active=active["version"])
        before = reg.status()
        d = tmp_path / "retry"
        shutil.copytree(root / "next-incoming", d)
        path = d / "increment.json"
        inc = read_json(path)
        for item in inc["records"]:
            if item["physical_id"] == "pump_add_1":
                item["physical_id"] = "load_cal_0"
            elif item["physical_id"] == "load_cal_0":
                item["physical_id"] = "pump_add_1"
    elif change == "labels":
        row["label"] = "PUMP_LOAD"
    elif change == "held_to_train":
        for sample in inc["records"]:
            if sample["role"] == "TRAIN":
                sample["physical_id"] = "pump_5"
                sample["record_id"] += "_copy"
                old_file = d / "train" / (sample["record_id"][:-5] + ".csv")
                new_file = d / "train" / (sample["record_id"] + ".csv")
                data = old_file.read_bytes().replace(b"2026-01-08", b"2026-02-08")
                for field in ("start_utc", "end_utc"):
                    sample[field] = sample[field].replace("2026-01-08", "2026-02-08")
                new_file.write_bytes(data)
                sample["source_sha256"] = sha256(data).hexdigest()
    elif change == "signal_reencoded":
        record = read_json(root / "base/audit.json")["records"][-1]
        data = (root / "base/validation" / (record["record_id"]+".csv")).read_bytes()
        data = data.replace(b"\n", b"\r\n")
        target = inc["records"][-1]
        target.update(start_utc=record["start_utc"], end_utc=record["end_utc"],
                      source_sha256=sha256(data).hexdigest())
        (d / "validation" / (target["record_id"] + ".csv")).write_bytes(data)
    write(path, inc)
    with pytest.raises(ContractRejected, match="HISTORICAL"):
        reg.update(d)
    assert reg.status() == before


@pytest.mark.parametrize("corrupt", ["signal", "report", "pointer", "history"])
def test_reject_damaged_registry(examples, tmp_path, corrupt):
    root, _, update, rejected = examples
    reg = clone(root, tmp_path)
    with sqlite3.connect(reg.path) as db:
        if corrupt == "signal":
            db.execute("UPDATE signals SET payload=x'ff'")
        elif corrupt == "report":
            db.execute("UPDATE versions SET body='{}' WHERE version=?", (update["version"],))
        elif corrupt == "pointer":
            db.execute("UPDATE transitions SET active=? WHERE revision=2", (rejected["version"],))
        else:
            db.execute("DELETE FROM transitions WHERE revision=1")
    with pytest.raises(ContractRejected, match="CORRUPT|UNAPPROVED"):
        reg.replay(read_json(root / "next/run.json"), root / "next/observations.csv",
                   embargo_seconds=1)


@pytest.mark.parametrize("case", ["empty", "other_sqlite", "text"])
def test_no_overwrite_of_unrelated_file(tmp_path, examples, case):
    root, *_ = examples
    path = tmp_path / "unrelated"
    if case == "other_sqlite":
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE original(id INTEGER PRIMARY KEY)")
    else:
        path.write_bytes(b"" if case == "empty" else b"unrelated")
    data = path.read_bytes()
    with pytest.raises((ContractRejected, sqlite3.DatabaseError)):
        ModelRegistry(path).register(root / "base", policy=read_json(root / "policy.json"))
    assert path.read_bytes() == data


def test_failed_activation_rolls_back_insertions(examples, tmp_path, monkeypatch):
    from phm_design.industrial import _store

    root, *_ = examples
    reg = clone(root, tmp_path, "parent.db")
    initial = reg.status()
    switch = _store.switch

    def interrupted(*args):
        switch(*args)
        raise OSError("interrupted")

    monkeypatch.setattr(_store, "switch", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        reg.update(root / "next-incoming", activate_if_passed=True)
    assert reg.status() == initial
    with sqlite3.connect(reg.path) as db:
        assert db.execute("select count(*) from signals").fetchone() == (64,)


@pytest.mark.parametrize("exclude", ["rated", "high_load", "hold_next_high_load_0"])
def test_old_context_and_new_context_must_each_be_represented(examples, tmp_path, exclude):
    root, initial, *_ = examples
    reg = clone(root, tmp_path, "parent.db")
    d = tmp_path / "partial"
    shutil.copytree(root / "next-incoming", d)
    inc = read_json(d / "increment.json")
    inc["records"] = [r for r in inc["records"] if r["role"] != "VALIDATION"
                      or exclude not in (r["environment_id"], r["physical_id"])]
    write(d / "increment.json", inc)
    result = reg.update(d, activate_if_passed=True)
    assert result["decision"] == "REJECTED" and result["active"] == initial["version"]
    assert any("VALIDATION" in r for r in result["gate"]["reasons"])


def test_cli_stale_output_cannot_change_a_version_and_rejection_is_visible(examples, tmp_path):
    root, base, update, _ = examples
    reg = clone(root, tmp_path, "parent.db")

    def run(command, *args, name=None, code=0):
        out = tmp_path / ((name or command) + ".json")
        cli = [command, "--registry", reg.path, "--output", out, *args]
        assert main(list(map(str, cli))) == code
        return read_json(out)

    out = tmp_path / "delta"
    assert main(list(map(str, ["increment", "--previous", root / "base",
                               "--expanded", root / "next", "--output", out]))) == 0
    r = run("update", "--incoming", out, "--expected-active", base["version"])
    assert r["decision"] == "PENDING" and r["version"] == update["version"]
    with pytest.raises(SystemExit):
        run("activate", "--version", r["version"], name="update")
    assert reg.status()["revision"] == 1
    run("activate", "--version", r["version"])
    failed = run("update", "--incoming", root / "bad-incoming", "--activate-if-passed",
                 name="bad", code=3)
    assert run("review", "--version", failed["version"]) == failed
    assert run("status")["active"] == update["version"]
    assert run("future", "--run", root / "next/run.json",
               "--observations", root / "next/observations.csv",
               "--embargo-seconds", 3600)["active_version"] == update["version"]
    assert run("rollback", "--expected-active", update["version"])["active"] == base["version"]


def test_unlabelled_first_visit_cannot_imply_admission(examples, tmp_path):
    root, initial, *_ = examples
    reg = clone(root, tmp_path, "parent.db")
    before = reg.status()
    run = read_json(root / "next/run.json")
    raw = root / "next/observations.csv"
    screened = reg.screen(run, raw)
    assert screened["reference_status"] == "NEEDS_DATA"
    assert not screened["learned_from_run"] and not screened["independent_validation"]
    assert screened["assessment_coverage"] == 0 and screened["events"] == []
    assert all(w["state"] == "UNKNOWN" for w in screened["windows"])
    known_mode = reg.screen(read_json(root / "base/run.json"), root / "base/observations.csv",
                            expected_active=initial["version"])
    assert known_mode["reference_status"] == "AVAILABLE" and known_mode["assessment_coverage"] == 1
    assert reg.status() == before
    with pytest.raises(ContractRejected, match="ALREADY_SEEN"):
        reg.screen(dict(run, physical_id="pump_5"), raw)  # historical validation
    with pytest.raises(ContractRejected, match="ALREADY_SEEN"):
        reg.screen(dict(run, physical_id="pump_1"), raw)  # TRAIN
    with pytest.raises(ContractRejected, match="EQUIPMENT_OR_UNIT"):
        reg.screen(dict(run, units={}), raw)
    assert reg.status() == before


def test_budget_is_trimmed_before_a_single_fitting_call(monkeypatch, examples, tmp_path):
    from phm_design.industrial import autodesign

    root, *_ = examples
    cards = tmp_path / "cards"
    cards.mkdir()
    for name in ("equipment", "trial", "monitor", "train"):
        shutil.copyfile(root / "base" / (name + ".json"), cards / (name + ".json"))
    train = read_json(cards / "train.json")
    for i, r in enumerate(train["records"]):
        r["physical_id"] = "unit_" + str(i // 2)
    write(cards / "train.json", train)

    def check(equipment, train, trial, *args, **kwargs):
        assert trial["budget"]["max_trials"] == 5  # floor((64 - 1) / 12)
        assert kwargs["fault_sensitive"]
        raise RuntimeError("budget checked")

    monkeypatch.setattr(autodesign, "Monitor", check)
    with pytest.raises(RuntimeError, match="budget checked"):
        design_project(cards)
    assert read_json(cards / "trial.json")["budget"]["max_trials"] == 6


def test_cli_inactive_registry_preserves_failed_activation_and_file_policy(examples, tmp_path):
    root, *_ = examples
    path = tmp_path / "fleet.db"
    args = ["register", "--registry", str(path), "--project", str(root / "base"),
            "--policy", str(root / "policy.json"), "--output", str(tmp_path / "missing/base.json")]
    with pytest.raises(SystemExit):
        main(args)
    assert not path.exists()
    args[-1] = str(tmp_path / "base.json")
    assert main(args) == 0
    reg = ModelRegistry(path)
    data = read_json(args[-1])
    assert data["decision"] == "PENDING" and reg.status()["active"] is None
    reg.activate(data["version"])
    screen = tmp_path / "screen.json"
    assert main(["screen", "--registry", str(path), "--run", str(root / "next/run.json"),
                 "--observations", str(root / "next/observations.csv"), "--output", str(screen)]) == 0
    assert read_json(screen)["reference_status"] == "NEEDS_DATA"


def test_missing_requested_provider_blocks_activation(examples, tmp_path, monkeypatch):
    import sys

    root, *_ = examples
    monkeypatch.setitem(sys.modules, "dor", None)
    registry = ModelRegistry(tmp_path / "backend.db")
    with pytest.raises(ContractRejected, match="DOR_UNAVAILABLE"):
        registry.register(root / "base", policy=read_json(root / "policy.json"),
                          localization="dor", activate_if_passed=True)
    assert registry.status()["versions"] == []


def test_large_fleet_refused_before_materializing_quadratic_folds():
    from phm_design.industrial_contracts.design_engine import _group_folds

    rows = [{"physical_id": f"asset{i}", "label": label}
            for i in range(10_000) for label in ("NORMAL", "FAULT")]
    folds, reason = _group_folds({"records": rows}, {
        "validation_target": "unseen_physical_device", "labels": ["NORMAL", "FAULT"]})
    assert not folds and "BUDGET" in reason
