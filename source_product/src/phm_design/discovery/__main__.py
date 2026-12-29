"""Command line for reproducible single-acquisition discovery."""
import argparse
import json
from pathlib import Path

from ..composition.documents import load_file, write_json
from .design import schema
from .view import render
from .workflow import run, view_payload


def main(argv=None):
    cli = argparse.ArgumentParser(prog="python -m phm_design.discovery")
    sub = cli.add_subparsers(dest="cmd", required=True)
    for action in ("schema", "plan", "run", "replay", "view"):
        p = sub.add_parser(action)
        p.add_argument("--out", type=Path, required=True)
        if action != "schema":
            p.add_argument("--data", type=Path, required=True)
        if action in ("run", "plan", "replay"):
            p.add_argument("--config", type=Path, required=True)
        if action in ("view", "replay"):
            p.add_argument("--run", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        if args.cmd == "schema":
            write_json(args.out, schema())
        elif args.cmd == "view":
            doc = render(view_payload(args.data, args.run))
            with args.out.open("x", encoding="utf-8", newline="") as stream:
                stream.write(doc)
        else:
            files = run(args.data, load_file(args.config), args.out, replay=getattr(args, "run", None),
                        plan_only=args.cmd == "plan")
            plan = files["plan.json"]
            print(json.dumps(dict(regression_tasks=len(plan["tasks"]), transitions=len(plan["events"]),
                                  approved=False, run_digest=files.get("summary.json", {}).get("artifact_sha256"))))
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
