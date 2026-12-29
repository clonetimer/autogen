"""Offline CLI for equipment knowledge cards."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ..composition.documents import load_file, write_json, write_folder
from . import compile_case, csv_sample, read_case, schema
from .bridge import cross_plan
from .view import render


def main(argv=None):
    parser = argparse.ArgumentParser(description="工业设备机理知识与信息关系图")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("schema", "导出知识卡 JSON Schema"), ("build", "编译知识卡，可复用观测摘要"),
        ("observe", "加入已分段对齐 CSV 的训练证据"), ("guard", "复核 V9 同刻重建候选"),
        ("verify", "重建关系图与输入策略，核对摘要"), ("view", "生成离线 HTML"),
    ]:
        p = commands.add_parser(name, help=help_text)
        if name != "verify":
            p.add_argument("--out", required=True, type=Path)
        if name in ("build", "observe", "guard"):
            p.add_argument("--card", required=True, type=Path)
        if name == "build":
            p.add_argument("--observations", type=Path)
        elif name == "observe":
            p.add_argument("--csv", required=True, type=Path)
            p.add_argument("--train-end", required=True, type=int)
        elif name == "guard":
            p.add_argument("--data", required=True, type=Path)
            p.add_argument("--config", required=True, type=Path)
        elif name in ("view", "verify"):
            p.add_argument("--run", required=True, action="append", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command in ("view", "verify"):
            cases = [read_case(folder) for folder in args.run]
            if args.command == "view":
                text = render(cases)
                with args.out.open("x", encoding="utf-8", newline="") as f:
                    f.write(text)
            for case in cases:
                print(case["graph"]["id"], case["graph"]["artifact_sha256"])
        elif args.command == "schema":
            write_json(args.out, schema())
        else:
            card = load_file(args.card)
            if args.command == "guard":
                write_json(args.out, cross_plan(card, args.data, load_file(args.config)))
            elif args.command == "build":
                obs = load_file(args.observations) if args.observations else None
                write_folder(args.out, compile_case(card, observations=obs))
            else:
                write_folder(args.out, compile_case(card, csv_sample(card, args.csv, args.train_end)))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
