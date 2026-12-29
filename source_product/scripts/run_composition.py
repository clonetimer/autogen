"""Offline reproduction of independent task, component and transfer changes."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from examples.composition.paired import make_paired
from examples.design_input.make_bundles import make_bundles
from phm_design.composition import (
    convert_v6, design, evaluate, preflight, read_cards, samples, schemas, transfer_cards, write_cards,
)
from phm_design.composition.documents import conversion_receipt, load_file, write_folder, write_json
from phm_design.io import digest
from scripts.probe_composition import run as probe
from scripts.render_composition import render


def _custom(c):
    """Change just the catalog. No operator-specific change to the assembler."""
    result = deepcopy(c)
    old = {item["id"]: item for item in result["components"]["items"]}
    alternative = dict(id="mean_tail4", role="readout", inputs=["sequence"], output="vector",
                       nodes=[dict(op="mean", inputs=["x0"], args={}),
                              dict(op="tail_mean", inputs=["x0"], args={"window": 4}),
                              dict(op="concat", inputs=["n0", "n1"], args={})])
    result["components"]["items"] = [old["mean"], alternative, old["head"]]
    return result


def fixtures(root):
    """Generate four independent descriptors and synthetic CSVs, with no torch import."""
    root = Path(root)
    root.mkdir(parents=True)
    write_folder(root / "schemas", {k + ".schema.json": v for k, v in schemas().items()})
    with TemporaryDirectory(dir=root) as tmp:
        v6 = Path(tmp) / "v6"
        make_bundles(v6)
        for name in ("pump", "quality", "sorting", "pump-update"):
            directory = root / name
            directory.mkdir()
            shutil.move(str(v6 / name), str(directory / "samples"))
            if name != "pump-update":
                contract = load_file(directory / "samples" / "contract.json")
                cards = convert_v6(contract)
                write_cards(cards, directory / "cards", conversion=conversion_receipt(contract, cards))
        paired = Path(tmp) / "paired"
        make_paired(paired)
        for name in ("phase", "mass"):
            shutil.move(str(paired / name), str(root / name))
    write_cards(_custom(read_cards(root / "pump" / "cards")), root / "custom" / "cards")


def _fit(directory, source, *, parent=None):
    cards = read_cards(directory / "cards")
    rows, values = samples(cards, source)
    prepared = preflight(cards, rows, values, parent=parent)
    model, report = design(cards, rows, values, parent=parent)
    plan = report.pop("plan")
    if prepared != plan or plan["planned_fit_calls"] != report["actual_fit_calls"]:
        raise ValueError("NON_REPRODUCIBLE_PLAN")
    write_folder(directory / "fit", {"graph.json": model["graph"], "model.json": model,
                                     "plan.json": plan, "report.json": report})
    (directory / "network.html").write_text(render(cards, plan, report), encoding="utf-8")
    spec = next(s for s in plan["candidates"] if s["graph_sha256"] == report["selected_graph_sha256"])
    return dict(train_records=plan["records"], train_devices=plan["devices"],
                method=plan["method"], proposed=plan["evaluated_graphs"], feasible=plan["feasible_graphs"],
                shortlisted=len(plan["candidates"]), fits=report["actual_fit_calls"],
                parameters=spec["parameters"], trainable=report["refit"]["trainable_parameters"],
                macs=spec["macs"], nodes=model["graph"]["nodes"],
                output_shape=spec["output_shape"], metric=report["metric"],
                model_sha256=model["artifact_sha256"])


def _snapshot(directory):
    return load_file(directory / "fit" / "model.json")


def _study(root):
    summary = {}
    for name in ("pump", "quality", "sorting", "phase", "mass", "custom"):
        source = root / ("pump" if name == "custom" else name) / "samples"
        summary[name] = _fit(root / name, source)
    # Compare three strategies fixed in advance, all on the same submitted new TRAIN.
    # Do not choose a branch based on any later evaluation.
    parent = _snapshot(root / "pump")
    cards = read_cards(root / "pump" / "cards")
    plan = load_file(root / "pump" / "fit" / "plan.json")
    spec = next(s for s in plan["candidates"] if s["graph"] == parent["graph"])
    body = [n["id"] for n in spec["nodes"] if n["role"] != "head" and n["parameters"]]
    strategies = {"pump-update": "head", "pump-all": "all"}
    if body:
        strategies["pump-body"] = body[:1]
    for name, trainable in strategies.items():
        derived = transfer_cards(cards, parent, trainable=trainable, steps=10)
        write_cards(derived, root / name / "cards")
        summary[name] = _fit(root / name, root / "pump-update" / "samples", parent=parent)
        summary[name]["unfreeze"] = trainable
    for key in ("data", "components", "strategy"):
        if ((root / "phase" / "cards" / (key + ".json")).read_bytes() !=
                (root / "mass" / "cards" / (key + ".json")).read_bytes()):
            raise ValueError("PAIRED_INPUT_CHANGED")
    for signal in (root / "phase" / "samples" / "signals").glob("*.csv"):
        if signal.read_bytes() != (root / "mass" / "samples" / "signals" / signal.name).read_bytes():
            raise ValueError("PAIRED_SIGNAL_CHANGED")
    # Validation is opened only after all choices and fitted snapshots are final.
    for name in ("pump", "phase", "mass", *strategies):
        directory = root / name
        test = root / ("pump-update" if name in strategies else name) / "samples"
        current = read_cards(directory / "cards")
        result = evaluate(current, _snapshot(directory), *samples(current, test, "VALIDATION"),
                          parent=parent if name in strategies else None)
        write_json(directory / "validation.json", result)
        summary[name]["independent_devices"] = result["held_devices"]
        summary[name]["independent_records"] = result["held_records"]
        summary[name]["held_worst"] = result["candidate"]["worst_score"]
        summary[name]["held_macro"] = result["candidate"]["macro_score"]
        if result["parent"]:
            summary[name]["parent_held_worst"] = result["parent"]["worst_score"]
            summary[name]["parent_held_macro"] = result["parent"]["macro_score"]
    controls = probe()
    write_json(root / "controls.json", controls)
    evidence = dict(schema="phm.autogen.composition-demo.v1", origin="synthetic", cases=summary,
                    controls_sha256=digest(controls), used_holdout_for_selection=False,
                    production_approved=False, publication_performed=False)
    write_json(root / "summary.json", evidence)
    return evidence


def run(root):
    import torch

    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        fixtures(root)
        return _study(Path(root))
    finally:
        torch.set_num_threads(old)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="新的结果目录")
    parser.add_argument("--inputs-only", action="store_true", help="只生成观测和描述")
    args = parser.parse_args()
    if args.inputs_only:
        fixtures(args.out)
    else:
        results = run(args.out)
        for key, trial in results["cases"].items():
            print(key, "fits", trial["fits"], "parameters", trial["parameters"],
                  "trained", trial["trainable"], "held_macro", trial.get("held_macro"))
