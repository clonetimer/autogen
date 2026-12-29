"""Evidence-bound review, graph selection, supervised transfer and isolated evaluation."""
import csv
import json
from pathlib import Path
from shutil import copytree

import pytest

from examples.semantics.field_cases import make_cases
from phm_design.composition import transfer_cards
from phm_design.composition.documents import load_file, write_folder
from phm_design.io import digest
from phm_design.semantics.workflow import evaluate_case, fit_case, read_case, review


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    root = tmp_path_factory.mktemp("field") / "examples"
    make_cases(root)
    return root


@pytest.fixture(scope="module")
def cpu():
    torch = pytest.importorskip("torch")
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _graph(*blocks):
    nodes = [dict(id=f"n{i}", component=block, inputs=["input" if not i else f"n{i-1}"])
             for i, block in enumerate(blocks)]
    return dict(schema="phm.autogen.network.v1", nodes=nodes, output=nodes[-1]["id"])


def _replace(file, **changes):
    content = load_file(file)
    content.update(changes)
    file.write_text(json.dumps(content), encoding="utf-8")


def _rewrite(file, transform):
    with file.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        data = transform(list(reader))
    with file.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, reader.fieldnames)
        writer.writeheader()
        writer.writerows(data)


def _assert_digest(doc, key):
    assert doc[key] == digest({k: v for k, v in doc.items() if k != key})


def _codes(result):
    _assert_digest(result, "review_sha256")
    assert not result["production_approved"]
    return {i["code"]: i["severity"] for i in result["issues"]}


@pytest.mark.parametrize("name,code", [
    ("aggregated", "MIN_HZ"), ("weak", "LABEL_VERIFICATION"), ("alarm_only", "MISSING_BINDING"),
])
def test_blocked_survey_never_opens_files_or_compiles(cases, name, code, monkeypatch, tmp_path):
    import phm_design.semantics.workflow as wf

    def unexpected(*args, **kwargs):
        pytest.fail("must stop at declaration boundary")

    monkeypatch.setattr(wf, "load_batch", unexpected)
    monkeypatch.setattr(wf, "_preflight", unexpected)
    result = review(*read_case(cases / name), tmp_path)
    assert result["status"] == "BLOCKED" and _codes(result)[code] == "BLOCK"
    assert result["profile"] is result["intake"] is result["search"] is None


def test_static_then_train_only_then_late_receipt(cases):
    case = cases / "compressor"
    cards, obs, needs = read_case(case)
    static = review(cards, obs, needs)
    assert static["status"] == "NEEDS_SAMPLES" and not _codes(static)
    intake = review(cards, obs, needs, case / "raw", intake_only=True)
    assert intake["status"] == "SAMPLES_CHECKED" and intake["search"] is None
    assert intake["inputs"] == static["inputs"] and intake["review_sha256"] != static["review_sha256"]
    assert intake["intake"]["labels_after_decision"] == intake["profile"]["records"] == 32
    assert intake["profile"]["scope"] == "TRAIN_ONLY" and not intake["profile"]["labels_used"]
    assert intake["profile"]["channels"][0]["same_statistics_different_order"] > 0
    blocked = review(cards, obs, needs, cases / "late" / "raw")
    assert blocked["status"] == "BLOCKED" and _codes(blocked)["LATE_FEATURE"] == "BLOCK"
    with pytest.raises(ValueError, match="LATE_FEATURE"):
        fit_case(cases / "late")


def test_measured_constants_block_only_when_needed(cases, tmp_path):
    case = copytree(cases / "compressor", tmp_path / "sensor")
    cards, obs, needs = read_case(case)
    # Preserve device differences but remove every within-window change.
    _rewrite(case / "raw/train.points.csv",
             lambda rows: [dict(r, value=int(r["physical_id"][-2:])) for r in rows])
    result = review(cards, obs, needs, case / "raw")
    assert result["status"] == "BLOCKED" and result["search"] is None
    assert result["profile"]["channels"][0]["constant_windows"] == result["profile"]["records"]
    assert _codes(result)["NO_OBSERVED_VARIATION"] == "BLOCK"
    needs["requirements"][0]["priority"] = "preferred"
    res = review(cards, obs, needs, case / "raw", intake_only=True)
    assert res["status"] == "SAMPLES_CHECKED" and _codes(res)["NO_OBSERVED_VARIATION"] == "WARN"


def test_requirements_before_budget_and_no_fixed_graph_escape(cases, cpu):
    case = cases / "compressor"
    cards, obs, needs = read_case(case)
    cards["strategy"]["max_candidates"] = 1
    result = review(cards, obs, needs, case / "raw")
    assert result["status"] == "READY" and not _codes(result)
    s = result["search"]
    assert s["feasible_graphs"] > s["compatible_graphs"] > s["shortlisted"] == 1
    assert s["evidence"] == "STRUCTURAL_ONLY" and not s["labels_used_to_shortlist"]
    candidate, = s["candidates"]
    assert {"level", "local_order"} <= set(candidate["provides"])
    assert all(m["met"] for m in candidate["matches"])
    only_mean = _graph("mean", "head")
    rejected = review(cards, obs, needs, case / "raw", graph=only_mean)
    assert rejected["status"] == "BLOCKED" and _codes(rejected)["NO_MATCHING_PATH"] == "BLOCK"
    assert rejected["rejections"] == [dict(reason="MISSING_PATH:local_order", count=1, example=only_mean)]
    with pytest.raises(ValueError, match="NO_MATCHING_PATH"):
        fit_case(case, graph=only_mean)
    # Without a path for the preference, the mandatory evidence still suffices.
    required = review(cards, obs, needs, case / "raw", graph=_graph("conv", "mean", "head"))
    assert required["status"] == "READY" and _codes(required)["PREFERENCE_UNMET"] == "WARN"


def test_missing_measurement_cannot_be_replaced_by_matching_operator(cases, cpu):
    case = cases / "inspection"
    cards, obs, needs = read_case(case)
    needs["requirements"][1]["channels"].append("absent_probe")
    result = review(cards, obs, needs, case / "raw", graph=_graph("dense", "head"))
    assert result["status"] == "READY" and _codes(result)["MISSING_CHANNEL"] == "WARN"
    candidate, = result["search"]["candidates"]
    required, optional = candidate["matches"]
    assert required["met"] and optional["mechanism_present"]
    assert not optional["data_supported"] and not optional["met"]
    needs["requirements"][1]["priority"] = "required"
    blocked = review(cards, obs, needs, case / "raw")
    assert blocked["status"] == "BLOCKED" and blocked["intake"] is None


def test_selection_and_frozen_evaluation_open_disjoint_files(cases, tmp_path, monkeypatch, cpu):
    case = copytree(cases / "compressor", tmp_path / "field")
    _replace(case / "cards/strategy.json", max_candidates=1, steps=2)
    original = Path.open
    allowed, opened = "train", set()

    def guarded(path, *args, **kwargs):
        if path.parent == case / "raw":
            assert path.name.startswith(allowed + ".")
            opened.add(path.name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    bundle = fit_case(case)
    result, evidence = bundle["review.json"], bundle["evidence.json"]
    plan, study = bundle["plan.json"], bundle["report.json"]
    for obj, key in ((evidence, "evidence_sha256"), (result, "review_sha256"),
                     (plan, "plan_sha256"), (study, "study_sha256")):
        _assert_digest(obj, key)
    assert evidence["inputs"] == result["inputs"]
    assert evidence["trace_sha256"] == digest(bundle["trace.json"])
    assert evidence["review_sha256"] == result["review_sha256"]
    assert evidence["model_sha256"] == bundle["model.json"]["artifact_sha256"]
    assert evidence["study_sha256"] == study["study_sha256"]
    assert study["plan_sha256"] == result["plan_sha256"] == plan["plan_sha256"]
    assert plan["train_sha256"] == bundle["model.json"]["train_sha256"]
    assert study["actual_fit_calls"] == plan["planned_fit_calls"] == 5
    assert all(f["physical_id"] not in f["training_devices"]
               for f in study["candidates"][0]["folds"])
    assert opened == {"train.windows.csv", "train.points.csv", "train.orders.csv"}
    assert not evidence["production_approved"] and not study["independent_validation"]
    write_folder(tmp_path / "fit", bundle)
    allowed, opened = "validation", set()
    assessed = evaluate_case(case, tmp_path / "fit")
    assert opened == {"validation.windows.csv", "validation.points.csv", "validation.orders.csv"}
    assert set(evidence["reference_hashes"]).isdisjoint(assessed["intake"]["reference_hashes"])
    assert assessed["evidence_sha256"] == evidence["evidence_sha256"]
    assert not assessed["production_approved"] and not assessed["evaluation"]["used_for_selection"]
    assert assessed["evaluation"]["held_devices"] == 3
    _assert_digest(assessed, "result_sha256")


@pytest.fixture(scope="module")
def split_study(cases, tmp_path_factory, cpu):
    """Reserve one TRAIN gearbox for a new-device update before any fit or evaluation."""
    root = tmp_path_factory.mktemp("update")
    base = copytree(cases / "inspection", root / "base")
    update = copytree(cases / "inspection", root / "step")
    for filename in ("train.csv", "train.availability.csv"):
        _rewrite(base / "raw" / filename, lambda rows: [r for r in rows if r["physical_id"] != "gearbox_04"])
        _rewrite(update / "raw" / filename, lambda rows: [r for r in rows if r["physical_id"] == "gearbox_04"])
    _replace(base / "cards/strategy.json", max_candidates=1, steps=2)
    parent = root / "parent"
    bundle = fit_case(base)
    write_folder(parent, bundle)
    cards, _, _ = read_case(base)
    child = transfer_cards(cards, bundle["model.json"], trainable="head", steps=2)
    _replace(update / "cards/strategy.json", **child["strategy"])
    _replace(update / "info/observations.json", as_of_utc="2026-06-01T00:00:00Z")
    return parent, update


def test_tabular_transfer_locks_parent_and_compares_on_untouched_devices(split_study, tmp_path):
    parent, update = split_study
    old = load_file(parent / "evidence.json")
    bundle = fit_case(update, parent=parent)
    evidence, report = bundle["evidence.json"], bundle["report.json"]
    assert evidence["interface_sha256"] == old["interface_sha256"]
    assert evidence["inputs"] != old["inputs"]
    assert evidence["parent_evidence"] == old["evidence_sha256"]
    assert bundle["graph.json"] == load_file(parent / "graph.json")
    assert len(old["reference_hashes"]) == 36 and len(evidence["reference_hashes"]) == 48
    assert set(old["reference_hashes"]) < set(evidence["reference_hashes"])
    assert report["selection"] == "INHERITED_GRAPH" and report["actual_fit_calls"] == 1
    assert _codes(bundle["review.json"])["WINDOW_RECEIPT_ONLY"] == "WARN"
    assert report["refit"]["train_devices"] == ["gearbox_04"]
    assert bundle["review.json"]["profile"]["devices"] == 1
    child = tmp_path / "fitted"
    write_folder(child, bundle)
    compared = evaluate_case(update, child, parent=parent)["evaluation"]
    assert compared["held_devices"] == 3 and compared["held_records"] == 36
    assert compared["parent"]["artifact_sha256"] == old["model_sha256"]
    assert compared["candidate"]["artifact_sha256"] == evidence["model_sha256"]
    with pytest.raises(ValueError, match="WRONG_FIELD_PARENT"):
        evaluate_case(update, child, parent=child)


@pytest.mark.parametrize("split", ["train", "validation"])
def test_prior_confirmation_cannot_be_reused_in_new_batch_or_evaluation(split_study, tmp_path, split):
    parent, original = split_study
    update = copytree(original, tmp_path / "update")
    _rewrite(update / f"raw/{split}.availability.csv",
             lambda rows: [dict(rows[0], reference_id="lab_sample_01_00"), *rows[1:]])
    with pytest.raises(ValueError, match="REUSED_CONFIRMATION"):
        fitted = fit_case(update, parent=parent)
        assert split == "validation"
        write_folder(tmp_path / "fit", fitted)
        evaluate_case(update, tmp_path / "fit", parent=parent)


@pytest.mark.parametrize("section,change,code", [
    ("observations", dict(as_of_utc="2026-05-19T00:00:00Z"), "FIELD_SNAPSHOT_TIME"),
    ("needs", dict(action="转交另一现场作业"), "FIELD_MODEL_MISMATCH"),
    ("observations", dict(adapter="historian"), "ADAPTER_LAYOUT"),
])
def test_update_has_stable_semantics_and_nondecreasing_cutoff(split_study, tmp_path, section, change, code):
    parent, original = split_study
    update = copytree(original, tmp_path / "update")
    _replace(update / f"info/{section}.json", **change)
    with pytest.raises(ValueError, match=code):
        fit_case(update, parent=parent)


@pytest.mark.parametrize("tamper", ["model", "receipt", "reference_type", "new_cutoff"])
def test_field_snapshot_consistency_precedes_evaluation(split_study, tmp_path, tamper):
    parent, original = split_study
    update = copytree(original, tmp_path / "update")
    fitted = tmp_path / "child"
    bundle = fit_case(update, parent=parent)
    if tamper == "model":
        bundle["model.json"] = load_file(parent / "model.json")
    elif tamper == "receipt":
        bundle["evidence.json"]["as_of_utc"] = "2026-02-01T00:00:00Z"
    elif tamper == "reference_type":
        proof = bundle["evidence.json"]
        proof["reference_hashes"] = [[]]
        proof.pop("evidence_sha256")
        proof["evidence_sha256"] = digest(proof)
    else:
        _replace(update / "info/observations.json", as_of_utc="2026-06-02T00:00:00Z")
    write_folder(fitted, bundle)
    code = "FIELD_REFERENCE_HISTORY" if tamper == "reference_type" else "FIELD_MODEL_MISMATCH"
    with pytest.raises(ValueError, match=code):
        evaluate_case(update, fitted)
