"""Topological enumeration, public CLI, train-only selection and paired model review."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from examples.design_input.make_bundles import make_bundles
from phm_design.composition import (
    NoCandidate, convert_v6, design, evaluate, plan, predict, preflight, read_cards, samples,
    transfer_cards, validate_cards, write_cards,
)
from phm_design.composition.__main__ import main
from phm_design.composition.documents import load_file, write_json
from phm_design.io import digest


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    root = tmp_path_factory.mktemp("v7") / "samples"
    make_bundles(root)
    return root


def cards_at(path):
    return convert_v6(load_file(path / "contract.json"))


def test_lightweight_conversion_and_independent_schema(bundles, tmp_path):
    root = tmp_path / "cards"
    src = Path(__file__).resolve().parents[2] / "src"
    args = [sys.executable, "-I", "-S", "-c",
            "import sys;sys.path.insert(0,sys.argv.pop(1));"
            "sys.stdout.reconfigure(encoding='cp1252',errors='strict');"
            "from phm_design.composition.__main__ import main;"
            "assert 'torch' not in sys.modules;raise SystemExit(main())", str(src)]
    run = subprocess.run([*args, "convert", "--bundle", str(bundles / "pump"), "--out", str(root)],
                         stdout=subprocess.PIPE, check=True)
    receipt = load_file(root / "conversion.json")
    assert json.loads(run.stdout.decode("cp1252"))["note"] == receipt["note"]
    assert {"monitor", "acceptance", "search.encoders"} <= set(receipt["excluded"])
    assert digest(read_cards(root)) == receipt["cards_sha256"]
    assert main(["schema", "--out", str(tmp_path / "schemas")]) == 0
    assert len(list((tmp_path / "schemas").glob("*.schema.json"))) == 5
    assert main(["validate", "--kind", "data", "--input", str(root / "data.json")]) == 0
    assert main(["validate", "--kind", "task", "--input", str(root / "data.json")]) == 2
    with pytest.raises(FileExistsError):
        write_cards(read_cards(root), root)
    with pytest.raises(ValueError, match="V6_UPDATE"):
        cards_at(bundles / "pump-update")


@pytest.mark.parametrize("option", ["--graph", "--parent"])
def test_explicit_null_cannot_fall_back_to_automatic_design(bundles, tmp_path, option):
    root = tmp_path / "docs"
    write_cards(cards_at(bundles / "pump"), root)
    bad = tmp_path / "bad.json"
    write_json(bad, None)
    output = tmp_path / "plan.json"
    assert main(["plan", "--cards", str(root), option, str(bad), "--output", str(output)]) == 2
    assert not output.exists()


def test_readers_reject_typos_duplicates_and_wrong_semantics(bundles, tmp_path):
    c = cards_at(bundles / "pump")
    with pytest.raises(ValueError, match="INCREMENT"):
        samples(c, bundles / "pump-update")
    c["task"]["task"]["definition"] += " changed"
    with pytest.raises(ValueError, match="MISMATCH"):
        samples(c, bundles / "pump")
    write_cards(c, tmp_path / "docs")
    (tmp_path / "docs" / "task.json").write_text('{"schema":1,"schema":2}')
    with pytest.raises(ValueError, match="DUPLICATE"):
        read_cards(tmp_path / "docs")


@pytest.mark.parametrize("name", ["life", "furnace"])
def test_described_is_not_executable(bundles, name):
    cards = cards_at(bundles / name)
    validate_cards(cards)
    with pytest.raises(ValueError, match="UNSUPPORTED_TASK"):
        plan(cards)


def test_deterministic_typed_enumeration(bundles):
    pytest.importorskip("torch")
    cards = cards_at(bundles / "pump")
    before = deepcopy(cards)
    a = plan(cards, records=48, devices=4)
    assert a == plan(cards, records=48, devices=4)
    assert cards == before
    assert a["planned_fit_calls"] == 25
    assert len(a["candidates"]) == 6 and a["method"] == "automatic"
    assert a["evaluated_graphs"] == a["feasible_graphs"] + sum(x["count"] for x in a["excluded"])
    assert any(c["fusions"] for c in a["candidates"])
    assert any("MISMATCH" in row["reason"] for row in a["excluded"])
    assert all(c["input_shape"] == ["B", 32, 1] and c["output_shape"] == ["B", 2]
               for c in a["candidates"])
    assert len({digest(c["expanded"]) for c in a["candidates"]}) == 6
    cards["strategy"]["allow_parallel"] = False
    assert all(s["fusions"] == 0 for s in plan(cards)["candidates"])
    assert plan(cards, records=63, devices=63)["planned_fit_calls"] == 64
    with pytest.raises(ValueError, match="REFIT_BUDGET"):
        plan(cards, records=64, devices=64)


def test_infeasible_graphs_and_no_training_truncation(bundles):
    pytest.importorskip("torch")
    cards = cards_at(bundles / "pump")
    cards["strategy"].update(max_parameters=1, allow_parallel=False)
    with pytest.raises(NoCandidate) as fail:
        plan(cards)
    assert any("PARAMETER_BUDGET" in i["reason"] for i in fail.value.excluded)
    cards["strategy"].update(max_parameters=4)
    leaves = plan(cards)["candidates"]
    assert all(s["parameters"] <= 4 for s in leaves)
    cards["strategy"].update(max_memory_mb=1, max_parameters=4096)
    with pytest.raises(NoCandidate) as error:
        plan(cards, records=10000, devices=2)
    assert any(i["reason"] == "TRAIN_MEMORY_ESTIMATE" for i in error.value.excluded)
    cards["components"]["items"] = [item for item in cards["components"]["items"]
                                    if item["role"] != "readout"]
    with pytest.raises(ValueError, match="MISSING_READOUT"):
        plan(cards)


def test_new_macro_is_discovered_without_code_or_name_branch(bundles):
    pytest.importorskip("torch")
    cards = cards_at(bundles / "pump")
    example = dict(id="two_resolutions", role="readout", inputs=["sequence"], output="vector",
                   nodes=[dict(op="mean", inputs=["x0"], args={}),
                          dict(op="tail_mean", inputs=["x0"], args={"window": 4}),
                          dict(op="concat", inputs=["n0", "n1"], args={})])
    head = next(c for c in cards["components"]["items"] if c["role"] == "head")
    cards["components"]["items"] = [example, {**example, "id": "alias"}, head]
    cards["strategy"].update(max_depth=1, steps=2)
    p = plan(cards)
    assert any(x["reason"] == "DUPLICATE_EXPANSION" for x in p["excluded"])
    first = p["candidates"][0]
    assert first["parameters"] == 6 and first["primitive_count"] == 4
    assert first["nodes"][0]["shape"] == ["B", 2]
    m, r = design(cards, *samples(cards, bundles / "pump"), graph=first["graph"])
    assert m["graph"] == first["graph"] and r["actual_fit_calls"] == 5
    assert r["plan"]["method"] == "specified"
    cards["strategy"]["allow_parallel"] = False
    with pytest.raises(NoCandidate):
        plan(cards)


@pytest.mark.parametrize("name", ["quality", "sorting", "pump"])
def test_grouped_folds_bind_data_not_held_files(bundles, name, monkeypatch):
    pytest.importorskip("torch")
    folder = bundles / name
    c = cards_at(folder)
    c["strategy"].update(max_candidates=2, steps=2)
    original = Path.open

    def guard(self, *args, **kwargs):
        assert self.name not in ("calibration.csv", "unlabeled.csv", "validation.csv")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    rows, values = samples(c, folder)
    check = preflight(c, rows, values)
    model, report = design(c, list(reversed(rows)), values)
    assert report["plan"] == check and report["actual_fit_calls"] == 9
    assert model["train_sha256"] == report["refit"]["train_sha256"] == check["train_sha256"]
    assert not report["independent_validation"]
    for candidate in report["candidates"]:
        for fold in candidate["folds"]:
            assert fold["physical_id"] not in fold["training_devices"]
            assert len(fold["training_devices"]) == 3
    predictions = predict(c, json.loads(json.dumps(model)), list(values.values()))
    assert len(predictions) == len(rows)
    if name == "quality":
        assert all(type(p) is float for p in predictions)
    else:
        assert set(predictions) <= set(c["task"]["task"]["labels"])
    rows[0]["role"] = "VALIDATION"
    with pytest.raises(ValueError, match="TRAIN_ONLY"):
        design(c, rows, values)


def test_folds_fail_before_model_construction(bundles, monkeypatch):
    pytest.importorskip("torch")
    from phm_design.composition import learning

    c = cards_at(bundles / "pump")
    rows, values = samples(c, bundles / "pump")
    for r in rows:
        if r["physical_id"] == rows[0]["physical_id"]:
            r["label"] = c["task"]["task"]["labels"][0]
    monkeypatch.setattr(learning, "fit", lambda *a, **k: pytest.fail("fit called"))
    with pytest.raises(ValueError, match="BINARY_FOLD_MISSING"):
        design(c, rows, values)
    # Macro-F1 remains defined on a held device containing only one class.
    c["task"]["objective"]["metric"] = "macro_f1"
    assert preflight(c, rows, values)["planned_fit_calls"] == 25


def test_cli_component_update_and_paired_evaluation(bundles, tmp_path):
    pytest.importorskip("torch")
    root = tmp_path
    c = cards_at(bundles / "pump")
    c["strategy"].update(steps=3, max_depth=1)
    write_cards(c, root / "src")
    graph = dict(schema="phm.autogen.network.v1", output="n2",
                 nodes=[dict(id=f"n{i}", component=op, inputs=[f"n{i-1}" if i else "input"])
                        for i, op in enumerate(["conv", "mean", "head"])])
    write_json(root / "fixed.json", graph)

    def run(op, folder, **flags):
        args = [op, "--cards", str(root / folder)]
        for name, path in flags.items():
            args += ["--" + name, str(path)]
        return main(args)

    fixed = root / "fixed.json"
    source, target = bundles / "pump", bundles / "pump-update"
    assert run("inspect", "src", graph=fixed, output=root / "spec.json") == 0
    assert run("fit", "src", samples=source, graph=fixed, out=root / "fit") == 0
    old = root / "fit/model.json"
    assert run("transfer", "src", parent=old, trainable="n0", out=root / "next") == 0
    assert run("plan", "next", parent=old, samples=target, output=root / "check.json") == 0
    assert run("fit", "next", samples=target, parent=old, out=root / "updated") == 0
    model = root / "updated/model.json"
    check = load_file(root / "check.json")
    report = load_file(root / "updated/report.json")
    assert report["plan_sha256"] == check["plan_sha256"]
    assert report["actual_fit_calls"] == 1 and not report["candidates"]
    assert report["refit"]["trainable_nodes"] == ["n0"]
    assert report["refit"]["trainable_parameters"] == 24
    assert load_file(model)["weights"]["operators.n3.weight"] == load_file(old)["weights"]["operators.n3.weight"]
    assert run("evaluate", "next", samples=target, model=model, parent=old, output=root / "eval.json") == 0
    paired = load_file(root / "eval.json")
    assert paired["held_records"] == 72 and paired["held_devices"] == 6
    assert paired["parent"]["artifact_sha256"] == load_file(old)["artifact_sha256"]
    assert not paired["used_for_selection"] and not paired["production_approved"]
    assert run("fit", "next", parent=old, samples=source, out=root / "bad") == 2
    assert not (root / "bad").exists()
    assert run("fit", "next", samples=target, parent=old, out=root / "updated") == 2
    assert run("fit", "next", samples=target, graph=fixed, parent=old, out=root / "bad") == 2
    rows, values = samples(c, source)
    with pytest.raises(ValueError, match="VALIDATION_ONLY"):
        evaluate(c, load_file(old), rows, values)
    with pytest.raises(ValueError, match="REUSE_DEVICES"):
        evaluate(c, load_file(old), [{**row, "role": "VALIDATION"} for row in rows], values)
    write_json(root / "window.json", [next(iter(values.values()))])
    assert run("predict", "src", model=old, input=root / "window.json", output=root / "pred.json") == 0
    assert len(load_file(root / "pred.json")["predictions"]) == 1
