"""Offline field intake and supervised design entry point."""
import argparse
import json
from pathlib import Path
import sys

from ..composition import schemas as v7_schemas, validate_document as validate_v7
from ..composition.documents import load_file, write_folder, write_json
from . import (capabilities, check_annotations, evaluate_case, explore, fit_case,
               pretrain, read_case, read_wave_case, review, schemas, split_csv)


def _parser():
    p = argparse.ArgumentParser(description="现场观测、无标签波形复核与组件匹配")
    commands = p.add_subparsers(dest="op", required=True)
    for name, desc in (
        ("explore", "仅分析未标注波形并生成离线复核页面"),
        ("split", "将带采样序号的连续 CSV 无损切成未标注窗口"),
        ("annotations", "核对人工复核记录与原始窗口的对应关系"),
        ("pretrain", "对比掩码重建、线性插值与训练均值"),
        ("schema", "导出 V7 与 V8 的 JSON Schema"),
        ("capabilities", "根据算子配方推导能力与信息损失"),
        ("survey", "仅检查监督设计文档，不访问样本"),
        ("check", "检查监督数据和回执，不构建网络"),
        ("plan", "按结构、证据与任务筛选网络"),
        ("fit", "仅用 TRAIN 进行设备留一选型或迁移"),
        ("evaluate", "使用已冻结的模型单独复核 VALIDATION"),
    ):
        cmd = commands.add_parser(name, help=desc)
        if name not in {"schema", "annotations", "capabilities"}:
            cmd.add_argument("--case", required=True, type=Path)
        if name in {"split", "annotations", "capabilities"}:
            cmd.add_argument("--input", required=True, type=Path)
        if name == "split":
            for field in ("physical-id", "session-id", "environment-id", "start-utc"):
                cmd.add_argument("--" + field, required=True)
        if name == "annotations":
            cmd.add_argument("--review", required=True, type=Path)
        if name == "explore":
            cmd.add_argument("--limit", type=int, default=12)
            cmd.add_argument("--raw", type=Path, help="默认使用案例的 raw 目录")
        if name in {"fit", "evaluate", "plan"}:
            cmd.add_argument("--parent", type=Path, help="含 model.json 与 evidence.json 的父目录")
        if name in {"fit", "plan"}:
            cmd.add_argument("--graph", type=Path)
        if name == "evaluate":
            cmd.add_argument("--fitted", type=Path, required=True)
        directory = name in {"schema", "fit", "pretrain", "explore", "split"}
        cmd.add_argument("--out" if directory else "--output", type=Path, required=True,
                         help="新目录" if directory else "新的 JSON 文件")
    return p


def execute(a):
    op = a.op
    target = getattr(a, "out", None) or a.output
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"OUTPUT_EXISTS: {target}")
    graph = None
    if getattr(a, "graph", None) is not None:
        graph = load_file(a.graph)
        validate_v7("network", graph)
    if op == "split":
        return split_csv(*read_wave_case(a.case), a.input, a.out, physical_id=a.physical_id,
                         session_id=a.session_id, environment_id=a.environment_id, start_utc=a.start_utc)
    if op == "schema":
        write_folder(a.out, {k + ".schema.json": v for k, v in {**v7_schemas(), **schemas()}.items()})
    elif op == "explore":
        from .wave_view import render
        catalog = a.case / "cards/components.json"
        docs = {}
        if catalog.exists() or catalog.is_symlink():
            docs["components"] = load_file(catalog)
            validate_v7("components", docs["components"])
        files = explore(*read_wave_case(a.case), a.raw or a.case / "raw", limit=a.limit, **docs)
        report = files["review.json"]
        html = render(report)
        write_folder(a.out, files)
        with (a.out / "review.html").open("x", encoding="utf-8", newline="") as stream:
            stream.write(html)
        return dict(status="REVIEW_ONLY", records=report["records"], queued=len(report["queue"]),
                    review_sha256=report["review_sha256"], supervised_training_ready=False)
    elif op == "annotations":
        doc = check_annotations(load_file(a.review), load_file(a.input))
        write_json(a.output, doc)
        return doc
    elif op == "pretrain":
        files = pretrain(a.case)
        write_folder(a.out, files)
        return dict(status="RECONSTRUCTION_ONLY", macro_mae=files["reconstruction.json"]["macro_mae"],
                    production_approved=False)
    elif op == "capabilities":
        write_json(a.output, capabilities(load_file(a.input)))
    elif op in {"survey", "check", "plan"}:
        result = review(*read_case(a.case), None if op == "survey" else a.case / "raw",
                        parent=getattr(a, "parent", None), graph=graph, intake_only=op == "check")
        write_json(a.output, result)
        return dict(status=result["status"], issues=result["issues"][:10],
                    review_sha256=result["review_sha256"])
    elif op == "fit":
        files = fit_case(a.case, parent=a.parent, graph=graph)
        write_folder(a.out, files)
        return dict(status="FITTED", artifact_sha256=files["model.json"]["artifact_sha256"],
                    actual_fit_calls=files["report.json"]["actual_fit_calls"], production_approved=False)
    elif op == "evaluate":
        write_json(a.output, evaluate_case(a.case, a.fitted, parent=a.parent))
    return dict(status="OK", output=str(target))


def main(argv=None):
    a = _parser().parse_args(argv)
    try:
        result = execute(a)
    except (ValueError, OSError, OverflowError, ImportError, RuntimeError) as ex:
        print(json.dumps(dict(status="REJECTED", command=a.op, reason=str(ex)[:1300]),
                         ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 2 if result.get("status") == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
