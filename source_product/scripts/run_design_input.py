"""Reproduce the input kit and an offline, fully synthetic version review."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from examples.design_input.make_bundles import make_bundles
from phm_design.design_input import build_schema, check_bundle, design_bundle, propose_bundle
from phm_design.industrial import ModelRegistry
from phm_design.industrial_contracts.json_io import read_json
from scripts.render_design_input_form import TEMPLATES, render


def _save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _fields(node, prefix=""):
    for name, child in node.get("properties", {}).items():
        path = f"{prefix}.{name}" if prefix else name
        constraints = {k: v for k, v in child.items() if k in (
            "enum", "const", "pattern", "minimum", "maximum", "exclusiveMinimum",
            "maxLength", "minItems", "maxItems", "uniqueItems")}
        if "items" in child and not child["items"].get("properties"):
            constraints["items"] = child["items"]
        yield [path, child["type"], "所在对象必填" if name in node["required"] else "可选或条件必填",
               child["description"], json.dumps(constraints, ensure_ascii=False)]
        if "items" in child:
            yield from _fields(child["items"], path + "[]")
        else:
            yield from _fields(child, path)


def kit(out):
    examples = out / "bundles"
    make_bundles(examples)
    templates = {name: read_json(examples / name / "contract.json") for name in TEMPLATES}
    schema = build_schema()
    _save(out / "design-input.schema.json", schema)
    (out / "autogen-input-form.html").write_text(render(templates), encoding="utf-8")
    with (out / "fields.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["字段路径", "JSON 类型", "基本要求（跨字段规则另见指南）", "含义", "局部限制"])
        writer.writerows(_fields(schema))
    return examples


def _expect(report, status):
    if report["status"] != status:
        raise RuntimeError((report["status"], report["issues"], report.get("review", {})
                            .get("gate", {}).get("reasons")))


def run(out):
    import torch

    torch.set_num_threads(1)
    examples = kit(out)
    reports = out / "reports"
    reports.mkdir()
    summary = {"origin": "synthetic", "production_approved": False, "examples": {}}
    for name in TEMPLATES:
        check = check_bundle(examples / name)
        _save(reports / f"{name}.check.json", check)
        _expect(check, {"life": "UNSUPPORTED", "pump-update": "NEEDS_PARENT"}.get(name, "READY"))
        entry = dict(check=check["status"], records=check["train_records"])
        summary["examples"][name] = entry
        if check["status"] != "READY":
            continue
        _, designed = design_bundle(examples / name)
        _expect(designed, "DESIGNED")
        _save(reports / f"{name}.design.json", designed)
        study = designed["study"]
        if "neural" in study:
            study = study["neural"]["study"]
        plan = check["plan"]
        calls = study.get("actual_fit_calls", study.get("diagnostic_fit_calls"))
        if calls != plan["planned_fit_calls"] or designed["plan_sha256"] != check["plan_sha256"]:
            raise RuntimeError("preflight and fit disagree")
        selected = study["selected_spec"]["id"] if "selected_spec" in study else "isolation_forest"
        entry.update(engine=plan["engine"], diagnostic_fits=calls, candidates=len(plan["candidates"]),
                     selected=selected, metric=plan["metric"])
    db = out / "local.sqlite"
    registry = ModelRegistry(db)
    initial = propose_bundle(examples / "pump", db, mode="initial")
    _save(reports / "registration.json", initial)
    _expect(initial, "PENDING")
    registry.activate(initial["version"])
    # Only the generated copy is edited. A real batch must name its own active parent.
    root = examples / "pump-update"
    child = read_json(root / "contract.json")
    child["lifecycle"]["parent_version"] = initial["version"]
    _save(root / "contract.json", child)
    checked = check_bundle(root, registry=db)
    _expect(checked, "READY_FOR_UPDATE_REVIEW")
    _save(reports / "pump-update.bound.json", checked)
    proposal = propose_bundle(root, db, mode="update")
    _save(reports / "update.json", proposal)
    _expect(proposal, "PENDING")
    review = proposal["review"]
    study = review["neural"]["study"]
    if (registry.status()["active"] != initial["version"]
            or study["actual_fit_calls"] != checked["plan"]["planned_fit_calls"]):
        raise RuntimeError("review did not preserve the incumbent or the fit budget")
    registry.activate(proposal["version"])
    registry.rollback(expected_active=proposal["version"])
    status = registry.status()
    if status["active"] != initial["version"]:
        raise RuntimeError("rollback failed")
    _save(reports / "history.json", status)
    summary["update"] = dict(strategy=study["selected_strategy"], fits=study["actual_fit_calls"],
                             strategies=len(study["candidates"]), decision=proposal["status"],
                             gate_passed=review["gate"]["passed"],
                             validation_windows=review["candidate"]["aggregate"]["model"]["records"],
                             rollback_verified=True)
    _save(reports / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--kit-only", action="store_true", help="generate inputs without training")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    (kit if args.kit_only else run)(args.out)
