"""End-to-end contract, selection isolation and immutable version lineage."""
import json
from pathlib import Path
import shutil

import pytest

from examples.design_input.make_bundles import make_bundles
from phm_design.design_input import check_bundle, design_bundle, propose_bundle
from phm_design.design_input.__main__ import main
from phm_design.design_input.samples import read_split
from phm_design.industrial import ModelRegistry
from phm_design.industrial_contracts import ContractRejected


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    path = tmp_path_factory.mktemp("input") / "samples"
    make_bundles(path)
    return path


def _read(root):
    return json.loads((root / "contract.json").read_text(encoding="utf-8"))


def _save(root, c):
    (root / "contract.json").write_text(json.dumps(c), encoding="utf-8")


def _copy(bundles, tmp_path, name):
    return shutil.copytree(bundles / name, tmp_path / name)


def test_validate_without_csv_and_unknown_keys(bundles, tmp_path):
    c = _read(bundles / "quality")
    _save(tmp_path, c)
    assert check_bundle(tmp_path, contract_only=True)["status"] == "VALID"
    assert check_bundle(tmp_path)["status"] == "NEEDS_DATA"
    c["input"]["channels"][0]["available_at_decision"] = False
    c["task"].pop("label_source")
    c["typo"] = True
    _save(tmp_path, c)
    report = check_bundle(tmp_path)
    assert report["status"] == "INVALID" and not report["contract_valid"]
    assert {p["path"] for p in report["issues"]} >= {
        "/input/channels/0/available_at_decision", "/task/label_source", "/typo"}


@pytest.mark.parametrize("raw", ['{"task":1,"task":2}', '[NaN]', 'true',
                                 '[' * 2000 + ']' * 2000, '{"x":1e9999}'])
def test_reject_bad_json(tmp_path, raw):
    (tmp_path / "contract.json").write_text(raw)
    assert check_bundle(tmp_path)["status"] == "INVALID"


def test_cli_exit_status_and_no_clobber(bundles, tmp_path):
    out = tmp_path / "schema.json"
    assert main(["schema", "--output", str(out)]) == 0
    original = out.read_bytes()
    assert "lifecycle" in json.loads(original)["required"]
    with pytest.raises(SystemExit):
        main(["check", "--bundle", str(tmp_path), "--output", str(out)])
    assert original == out.read_bytes()
    for i, (command, path, expected) in enumerate((
        ("validate", bundles / "life", 0), ("samples", bundles / "life", 0),
        ("samples", bundles / "pump-update", 0), ("design", bundles / "life", 4),
        ("check", tmp_path, 2), ("check", bundles / "quality", 0))):
        result = tmp_path / f"out{i}.json"
        assert main([command, "--bundle", str(path), "--output", str(result)]) == expected
        assert not json.loads(result.read_bytes())["model_fitted"]


@pytest.mark.parametrize("name", ["quality", "sorting", "furnace"])
def test_domains_share_intake_not_estimators(bundles, name, tmp_path):
    pytest.importorskip("sklearn")
    root = _copy(bundles, tmp_path, name)
    a = check_bundle(root)
    assert a["status"] == "READY"
    for file in ("validation.csv", "calibration.csv", "unlabeled.csv"):
        (root / file).write_bytes(b"\xffinvalid\0")
    assert check_bundle(root) == a
    predictor, b = design_bundle(root)
    assert b["status"] == "DESIGNED" and predictor is not None
    assert not b["independent_validation"] and not b["production_approved"]
    assert b["plan_sha256"] == a["plan_sha256"]
    if name == "furnace":
        assert b["study"]["diagnostic_fit_calls"] == 1
        assert b["study"]["health_design"]["status"] == "PRESET"
    else:
        assert b["study"]["actual_fit_calls"] == b["plan"]["planned_fit_calls"] == 13
        assert b["plan"]["candidates"] == [row["spec"] for row in b["study"]["candidates"]]
        _, x = read_split(root, _read(root), "TRAIN")
        assert len(predictor.predict(list(x.values()))) == 60
    assert propose_bundle(root, tmp_path / "db", mode="initial")["status"] == "UNSUPPORTED"
    assert not (tmp_path / "db").exists()


def test_insufficient_data_and_budget_are_different(bundles, tmp_path):
    root = _copy(bundles, tmp_path, "sorting")
    c = _read(root)
    c["budget"]["max_parameters"] = 1
    _save(root, c)
    assert check_bundle(root)["status"] == "INFEASIBLE"
    csv = root / "train.csv"
    csv.write_bytes(b"".join(csv.read_bytes().splitlines(True)[:4]))
    assert check_bundle(root)["status"] == "NEEDS_DATA"


def test_unsupported_preserves_target_semantics(bundles, tmp_path):
    root = _copy(bundles, tmp_path, "life")
    m, r = design_bundle(root)
    assert not m and r["contract_valid"] and r["status"] == "UNSUPPORTED"
    assert r["train_records"] == 8 and not r["model_fitted"]
    c = _read(root)
    c["task"].update(kind="forecasting", horizon_seconds=60)
    c["data"].update(split="temporal_forward", embargo_seconds=60)
    c["objective"]["metric"] = "mae"
    _save(root, c)
    assert {x["code"] for x in check_bundle(root, contract_only=True)["capability_limits"]} == {
        "NO_ESTIMATOR", "NO_FORWARD_SEARCH"}
    root = _copy(bundles, tmp_path, "furnace")
    c = _read(root)
    c["input"]["channels"][0]["sampling_hz"] = 0.5
    _save(root, c)
    assert check_bundle(root)["status"] == "UNSUPPORTED"


def test_generic_waveform_without_monitor_or_chosen_model(bundles, tmp_path):
    pytest.importorskip("torch")
    root = _copy(bundles, tmp_path, "pump")
    c = _read(root)
    for k in ("monitor", "search", "acceptance"):
        del c[k]
    c["asset"]["family"] = "custom_factory"
    channel = c["input"]["channels"][0]
    channel["modality"] = "custom_probe"
    for k in ("statistic", "scale_floor"):
        del channel[k]
    del c["task"]["healthy_label"]
    c["task"]["labels"].reverse()
    c["budget"]["max_trials"] = 1
    _save(root, c)
    model, result = design_bundle(root)
    assert result["status"] == "DESIGNED", result["issues"]
    assert not result["plan"]["health_monitor"]
    assert result["plan"]["output_labels"] == c["task"]["labels"]
    assert "health_reference" not in result["plan"]
    rows, x = read_split(root, c, "TRAIN")
    preds = model.predict([x[r["record_id"]] for r in rows])
    assert len(preds) == len(rows) and set(preds) <= set(c["task"]["labels"])
    assert propose_bundle(root, tmp_path / "db", mode="initial")["status"] == "UNSUPPORTED"


def test_neural_search_is_preflight_and_train_only(bundles, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    root = _copy(bundles, tmp_path, "pump")
    original = Path.open

    def guarded(self, *args, **kwargs):
        assert self.name not in {"validation.csv", "calibration.csv", "unlabeled.csv"}
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    a = check_bundle(root)
    assert a["plan"]["planned_fit_calls"] == 25 and not a["model_fitted"]
    specs = a["plan"]["candidates"]
    assert {r["spec"]["family"] for r in specs} == {"linear", "cnn1d", "tcn", "gru"}
    assert any(s["components"]["fusion"] == "concat" for s in specs)
    _, b = design_bundle(root)
    actual = b["study"]["neural"]["study"]
    assert actual["actual_fit_calls"] == 25 and b["plan_sha256"] == a["plan_sha256"]
    assert [s["spec"] for s in specs] == [s["spec"] for s in actual["candidates"]]
    assert [s["estimated_tensor_bytes"] for s in specs] == [
        s["refit_tensor_bytes_estimate"] for s in actual["candidates"]]


def test_protected_roles_require_gate_and_new_assets(bundles, tmp_path):
    pytest.importorskip("torch")
    root = _copy(bundles, tmp_path, "pump")
    c = _read(root)
    _save(root, {k: v for k, v in c.items() if k != "acceptance"})
    db = tmp_path / "db"
    assert propose_bundle(root, db, mode="initial")["issues"][0]["code"] == "MISSING_GATE"
    _save(root, c)
    path = root / "validation.csv"
    path.unlink()
    assert propose_bundle(root, db, mode="initial")["status"] == "NEEDS_DATA"
    shutil.copyfile(root / "train.csv", path)
    report = propose_bundle(root, db, mode="initial")
    assert report["status"] == "INVALID" and not report["model_fitted"]
    assert not db.exists()


def test_continual_update_immutable_interface_and_reversible(bundles, tmp_path):
    pytest.importorskip("torch")
    db = tmp_path / "versions.db"
    reg = ModelRegistry(db)
    root = _copy(bundles, tmp_path, "pump-update")
    c = _read(root)
    assert design_bundle(root)[1]["status"] == "NEEDS_PARENT"
    assert check_bundle(root, registry=db)["status"] == "NEEDS_PARENT"
    assert not db.exists()
    initial = propose_bundle(bundles / "pump", db, mode="initial")
    assert initial["status"] == "PENDING" and reg.status()["active"] is None
    first = initial["version"]
    reg.activate(first)
    assert propose_bundle(root, db, mode="update")["status"] == "NEEDS_PARENT"
    with pytest.raises(ContractRejected, match="REGISTRY_INPUT_CONTRACT_CHANGED"):
        reg.update(tmp_path / "legacy")
    c["lifecycle"]["parent_version"] = first
    # The browser serializes 3.0 as 3, even on an unedited form.
    c["monitor"]["warning_z"] = int(c["monitor"]["warning_z"])
    c["input"]["channels"][0]["sampling_hz"] = 32.0
    _save(root, c)
    checked = check_bundle(root, registry=db)
    assert checked["status"] == "READY_FOR_UPDATE_REVIEW"
    assert checked["interface_sha256"] == initial["interface_sha256"]
    assert checked["plan"]["planned_fit_calls"] == 44
    train = root / "train.csv"
    raw = train.read_bytes()
    train.write_bytes(raw.replace(b",adapt_05,", b",adapt_01,"))
    _save(root, {**c, "lifecycle": {**c["lifecycle"], "use_unlabeled": False}})
    assert check_bundle(root, registry=db)["issues"][0]["code"] == "PHM_INTAKE_NEW_DEVICE_REQUIRED"
    train.write_bytes(raw)
    def first_signal(folder):
        record = (folder / "train.csv").read_text().splitlines()[1].split(",")[0]
        return folder / "signals" / (record + ".csv")

    copied = first_signal(bundles / "pump").read_text().splitlines()
    path = first_signal(root)
    window = path.read_bytes()
    shifted = [t.split(",")[0] + "," + src.split(",")[1]
               for t, src in zip(window.decode().splitlines(), copied, strict=True)]
    path.write_text("\n".join(shifted) + "\n")
    invalid = check_bundle(root, registry=db)
    assert invalid["issues"][0]["code"] == "PHM_HISTORICAL_TRAIN_WAVEFORM_REUSED"
    path.write_bytes(window)
    altered = _read(root)
    altered["input"]["channels"][0]["unit"] = "g"
    _save(root, altered)
    assert check_bundle(root, registry=db)["issues"][0]["path"] == "/input/channels/0/unit"
    for section, field in (("task", "definition"), ("asset", "family"),
                           ("task", "label_source"), ("budget", "seed"),
                           ("acceptance", "max_regression")):
        value = c[section][field]
        replacement = "changed" if isinstance(value, str) else 1
        _save(root, {**c, section: {**c[section], field: replacement}})
        blocked = propose_bundle(root, db, mode="update")
        assert blocked["status"] == "INCOMPATIBLE"
        assert blocked["issues"][0]["path"] == f"/{section}/{field}"
    assert len(reg.status()["versions"]) == 1
    _save(root, c)
    approved = propose_bundle(root, db, mode="update")
    assert approved["status"] == "PENDING", approved["issues"]
    assert reg.status()["active"] == first
    assert approved["review"]["input_contract"]["contract"] == c
    expected_bytes = max(checked["plan"]["pretraining_tensor_bytes"],
                         checked["plan"]["pooled_tensor_bytes"])
    assert approved["review"]["neural"]["study"]["refit_tensor_bytes_estimate"] == expected_bytes
    assert approved["review"]["input_contract"]["plan_sha256"] == checked["plan_sha256"]
    second = approved["version"]
    reg.activate(second)
    assert propose_bundle(root, db, mode="update")["status"] == "NEEDS_PARENT"
    assert reg.rollback(expected_active=second)["active"] == first
    assert reg.review(second)["decision"] == "INACTIVE"


def test_collection_instructions_match_live_reader(bundles, tmp_path):
    for name in ("pump", "pump-update", "sorting", "quality", "furnace", "life"):
        source = bundles / name
        c = _read(source)
        _save(tmp_path, c)
        report = check_bundle(tmp_path, contract_only=True)
        req = report["requirements"]
        for file, expected in req["index_columns"].items():
            header = (source / file).read_text(encoding="utf-8").splitlines()[0]
            assert header.split(",") == expected
        if "signal" in req:
            observed = next((source / "signals").glob("*.csv")).read_text().splitlines()
            assert observed[0].split(",") == req["signal"]["columns"]
            assert len(observed) - 1 == req["signal"]["rows"]
        if name in {"pump", "pump-update"}:
            assert req["version_review"]["min_calibration_devices_per_environment"] == 9
    assert check_bundle(bundles / "life")["train_support"]["right_censored"] == 5


def test_rejected_candidate_never_activates_even_when_requested(bundles, tmp_path):
    pytest.importorskip("torch")
    root = _copy(bundles, tmp_path, "pump")
    c = _read(root)
    c["acceptance"]["min_devices"] = 4  # only three validation assets
    c["budget"]["max_trials"] = 1
    c["search"] = {"encoders": ["linear"], "steps": 2}
    _save(root, c)
    db = tmp_path / "declined.db"
    out = tmp_path / "review.json"
    assert main(["register", "--bundle", str(root), "--registry", str(db), "--output",
                 str(out), "--activate-if-passed"]) == 3
    report = json.loads(out.read_bytes())
    assert report["status"] == "REJECTED" and not report["review"]["gate"]["passed"]
    assert ModelRegistry(db).status()["active"] is None


def test_memory_budget_filters_candidates_before_folds(bundles, tmp_path):
    pytest.importorskip("torch")
    root = _copy(bundles, tmp_path, "pump")
    c = _read(root)
    c["budget"]["max_memory_mb"] = 1
    _save(root, c)
    a = check_bundle(root)
    assert a["status"] == "READY" and a["plan"]["excluded"]
    assert all(item["estimated_tensor_bytes"] <= 1024 ** 2 for item in a["plan"]["candidates"])
    _, result = design_bundle(root)
    assert result["status"] == "DESIGNED"
    assert result["study"]["neural"]["study"]["actual_fit_calls"] == a["plan"]["planned_fit_calls"]


@pytest.mark.parametrize("name", ["pump", "quality", "sorting", "furnace"])
def test_unconfirmed_provenance_is_descriptive_only(bundles, tmp_path, name):
    root = _copy(bundles, tmp_path, name)
    c = _read(root)
    c["data"]["origin"] = "unknown"
    _save(root, c)
    assert check_bundle(root, contract_only=True)["contract_valid"]
    m, report = design_bundle(root)
    assert m is None and report["status"] == "NEEDS_DATA"
    assert report["issues"][0]["path"] == "/data/origin"


def test_fit_timeout_reports_the_budget_not_the_sample(bundles, tmp_path):
    pytest.importorskip("sklearn")
    root = _copy(bundles, tmp_path, "quality")
    c = _read(root)
    c["budget"]["max_fit_seconds"] = 1e-12
    _save(root, c)
    model, report = design_bundle(root)
    assert model is None and report["status"] == "INFEASIBLE"
    assert report["issues"][0]["path"] == "/budget/max_fit_seconds"
