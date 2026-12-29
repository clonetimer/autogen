"""Command-line entry for independent descriptions, synthesis and frozen evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ..io import digest
from . import (NoCandidate, convert_v6, design, evaluate, plan, predict, preflight,
               read_cards, samples, schemas, transfer_cards, validate_document, write_cards)
from .documents import conversion_receipt, load_file, write_folder, write_json


def _parser():
    parser = argparse.ArgumentParser(description="组件自动组网、离线训练和版本迁移")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("validate", help="独立核对一份描述或网络图")
    p.add_argument("--kind", choices=schemas().keys(), required=True)
    p.add_argument("--input", type=Path, required=True)
    for name, title in (
        ("schema", "导出四份描述与网络图的 JSON Schema"),
        ("convert", "从 V6 初始合同提取观测、目标和预算"),
        ("transfer", "从数值快照生成绑定父模型的迁移策略"),
        ("inspect", "核对一张指定组件图并展开算子"),
        ("plan", "自动组网，不拟合"),
        ("fit", "仅使用 TRAIN 选型或迁移"),
        ("predict", "以按通道排列的 JSON 批量数值推理"),
        ("evaluate", "冻结模型后独立核对 VALIDATION，可与父模型配对"),
    ):
        p = commands.add_parser(name, help=title)
        if name == "convert":
            p.add_argument("--bundle", type=Path, required=True)
        elif name != "schema":
            p.add_argument("--cards", type=Path, required=True)
        if name in ("fit", "plan", "evaluate"):
            p.add_argument("--samples", type=Path, required=name != "plan")
        if name in ("fit", "plan", "evaluate", "transfer"):
            p.add_argument("--parent", type=Path, required=name == "transfer")
        if name == "transfer":
            p.add_argument("--trainable", default="head", help="head、all 或逗号分隔的节点实例，如 n0,n2")
            p.add_argument("--steps", type=int)
        if name in ("fit", "plan", "inspect"):
            p.add_argument("--graph", type=Path, required=name == "inspect")
        if name in ("predict", "evaluate"):
            p.add_argument("--model", type=Path, required=True)
        if name == "predict":
            p.add_argument("--input", type=Path, required=True)
        if name in ("schema", "convert", "transfer", "fit"):
            p.add_argument("--out", type=Path, required=True, help="新目录，禁止覆盖")
        else:
            p.add_argument("--output", type=Path, required=True, help="新的 JSON 文件")
    return parser


def _execute(args):
    op = args.command
    if op == "validate":
        obj = load_file(args.input)
        validate_document(args.kind, obj)
        return dict(status="VALID", kind=args.kind, sha256=digest(obj))
    target = getattr(args, "out", None) or args.output
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"OUTPUT_EXISTS: {target}")
    if op == "schema":
        write_folder(args.out, {k + ".schema.json": doc for k, doc in schemas().items()})
        return dict(status="EXPORTED", directory=str(args.out))
    if op == "convert":
        contract = load_file(args.bundle / "contract.json")
        cards = convert_v6(contract)
        receipt = conversion_receipt(contract, cards)
        write_cards(cards, args.out, conversion=receipt)
        return dict(status="CONVERTED", excluded=receipt["excluded"], note=receipt["note"])
    cards = read_cards(args.cards)
    parent = graph = None
    if getattr(args, "parent", None) is not None:
        parent = load_file(args.parent)
        if not isinstance(parent, dict):
            raise ValueError("PARENT_OBJECT_REQUIRED")
    if getattr(args, "graph", None) is not None:
        graph = load_file(args.graph)
        validate_document("network", graph)
    if op == "transfer":
        selection = args.trainable
        if selection not in ("head", "all"):
            selection = [k.strip() for k in selection.split(",")]
        child = transfer_cards(cards, parent, trainable=selection, steps=args.steps)
        write_cards(child, args.out)
        return dict(status="PINNED", strategy=child["strategy"])
    if op == "fit":
        model, report = design(cards, *samples(cards, args.samples), parent=parent, graph=graph)
        write_folder(args.out, {"model.json": model, "graph.json": model["graph"],
                                "plan.json": report.pop("plan"), "report.json": report})
        return dict(status="FITTED", artifact_sha256=model["artifact_sha256"],
                    actual_fit_calls=report["actual_fit_calls"], production_approved=False)
    if op == "plan":
        result = (preflight(cards, *samples(cards, args.samples), parent=parent, graph=graph)
                  if args.samples else plan(cards, parent=parent, graph=graph))
    elif op == "inspect":
        from .compiler import analyze
        result = analyze(cards, graph)
    elif op == "predict":
        artifact = load_file(args.model)
        result = dict(schema="phm.autogen.composition-predictions.v1",
                      predictions=predict(cards, artifact, load_file(args.input)),
                      artifact_sha256=artifact["artifact_sha256"])
    else:
        result = evaluate(cards, load_file(args.model), *samples(cards, args.samples, "VALIDATION"),
                          parent=parent)
    write_json(args.output, result)
    return dict(status="OK", output=str(args.output))


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        outcome = _execute(args)
    except (ValueError, OSError, ImportError, RecursionError, OverflowError, RuntimeError) as exc:
        result = dict(status="REJECTED", command=args.command, reason=str(exc)[:1000])
        if isinstance(exc, NoCandidate):
            result["excluded"] = exc.excluded
        print(json.dumps(result, ensure_ascii=True, allow_nan=False), file=sys.stderr)
        return 2
    # Redirected Windows consoles can use a legacy code page. Keep Unicode
    # readable on UTF-8 streams and preserve all text via JSON escapes elsewhere.
    utf8 = (getattr(sys.stdout, "encoding", None) or "").lower() in {"utf-8", "utf8"}
    print(json.dumps(outcome, ensure_ascii=not utf8, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
