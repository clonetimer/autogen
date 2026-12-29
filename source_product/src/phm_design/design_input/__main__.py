"""Offline design-input CLI. Exit 2 invalid, 3 rejected, 4 not ready."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import build_schema, check_bundle, design_bundle, propose_bundle


def main(argv=None):
    parser = argparse.ArgumentParser(description="检查输入并按能力设计模型，默认不切换版本")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("schema", "validate", "samples", "check", "design", "register", "update"):
        p = sub.add_parser(name)
        p.add_argument("--output", type=Path, help="可选的新 JSON 文件，默认输出到终端")
        if name != "schema":
            p.add_argument("--bundle", required=True, type=Path, help="含 contract.json 的目录")
        publish = name in ("register", "update")
        if publish or name == "check":
            p.add_argument("--registry", required=publish, type=Path)
        if publish:
            p.add_argument("--activate-if-passed", action="store_true",
                           help="通过独立验收后切换本地版本")
    args = parser.parse_args(argv)
    op = args.command
    try:
        # Reserve a new file before making any registry changes.
        if args.output and getattr(args, "registry", None):
            if args.output.resolve() == args.registry.resolve():
                parser.error("报告与注册库路径必须不同")
        stream = args.output.open("x", encoding="utf-8") if args.output else sys.stdout
    except OSError as exc:
        parser.error(f"无法新建报告 {exc}")
    try:
        if op == "schema":
            report = build_schema()
        elif op == "validate":
            report = check_bundle(args.bundle, contract_only=True)
        elif op == "samples":
            report = check_bundle(args.bundle, samples_only=True)
        elif op == "check":
            report = check_bundle(args.bundle, registry=args.registry)
        elif op == "design":
            _, report = design_bundle(args.bundle)
        else:
            report = propose_bundle(args.bundle, args.registry,
                                    mode="initial" if op == "register" else "update",
                                    activate_if_passed=args.activate_if_passed)
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    finally:
        if args.output:
            stream.close()
    status = report.get("status")
    if op == "schema" or status in {"VALID", "SAMPLES_VALID", "READY", "READY_FOR_UPDATE_REVIEW",
                                    "DESIGNED", "ACTIVE", "PENDING"}:
        return 0
    return {"INVALID": 2, "INCOMPATIBLE": 2, "REJECTED": 3}.get(status, 4)


if __name__ == "__main__":
    raise SystemExit(main())
