"""Reproduce the synthetic few-shot pump study. Run from the source root."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from examples.industrial_phm.make_transfer import make_transfer
from phm_design.industrial import ModelRegistry, evaluate_events, write_increment
from phm_design.industrial_contracts.json_io import read_json
from .render_industrial_replay import render as replay_html
from .render_industrial_update import render as review_html


SEEDS = (2026, 2027, 2028)
CONFIG = {"widths": [6, 10], "kernels": [3, 5], "max_parameters": 4096,
          "max_candidates": 6, "steps": 32, "transfer_steps": 10, "learning_rate": 0.02}


def _save(path, data, *, mode="x"):
    with path.open(mode, encoding="utf-8", newline="\n") as out:
        json.dump(data, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
    return data


def run_demo(out, *, integrated=False, seed=SEEDS[0]):
    """Generate fixed signals and roles. Only network initialization varies by seed."""
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    fleet = out / "fleet"
    make_transfer(fleet)
    for snapshot in ("base", "next", "bad"):
        card = fleet / snapshot / "trial.json"
        trial = read_json(card)
        trial["budget"]["seed"] = seed
        _save(card, trial, mode="w")
    _save(out / "neural.json", CONFIG)
    registry = ModelRegistry(out / "fleet.db")
    options = dict(localization="dor", covariance=True) if integrated else {}
    reports = []
    result = {"seed": seed, "torch": str(torch.__version__), "integrated": integrated,
              "synthetic": True, "production_approved": False, "decisions": []}

    def record(name, report):
        reports.append(_save(out / (name + ".json"), report))
        result["decisions"].append(report["decision"])
        return report

    base = record("base", registry.register(
        fleet / "base", policy=read_json(fleet / "policy.json"), neural=CONFIG,
        activate_if_passed=True, **options))
    result["structure"] = base["neural"]["study"]["selected_spec"]
    if base["decision"] == "ACTIVE":
        run = read_json(fleet / "next/run.json")
        csv = fleet / "next/observations.csv"
        _save(out / "screen.json", registry.screen(run, csv, expected_active=base["version"]))
        write_increment(fleet / "base", fleet / "next", out / "next-incoming")
        updated = record("next", registry.update(
            out / "next-incoming", activate_if_passed=True, expected_active=base["version"]))
        result["strategy"] = updated["neural"]["study"]["selected_strategy"]
        result["controls"] = {k: v["target"] for k, v in updated["transfer_audit"]["controls"].items()}
        result["paired_deltas"] = updated["transfer_audit"]["comparisons"]
        result["legacy_delta"] = updated["gate"]["aggregate"]["model"]["delta"]
        if updated["decision"] == "ACTIVE":
            replay = _save(out / "replay.json", registry.replay(
                run, csv, embargo_seconds=3600, expected_active=updated["version"]))
            truth = read_json(fleet / "next/event-truth.json")
            _save(out / "events.json", evaluate_events(replay, truth))
            (out / "replay.html").write_text(replay_html(replay, truth=truth), encoding="utf-8")
            # Exercise rollback on a consistent copy. The working database stays usable.
            with TemporaryDirectory() as tmp:
                backup = ModelRegistry(Path(tmp) / "rollback.db")
                with closing(sqlite3.connect(registry.path)) as src, closing(sqlite3.connect(backup.path)) as dst:
                    src.backup(dst)
                _save(out / "rollback-on-copy.json", backup.rollback(expected_active=updated["version"]))
            write_increment(fleet / "next", fleet / "bad", out / "bad-incoming")
            record("bad", registry.update(out / "bad-incoming", activate_if_passed=True,
                                          expected_active=updated["version"]))
    _save(out / "status.json", registry.status())
    (out / "review.html").write_text(review_html(reports), encoding="utf-8")
    return _save(out / "summary.json", result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="A new output directory")
    parser.add_argument("--integrated", action="store_true", help="Require DOR and torch_like")
    parser.add_argument("--multi-seed", action="store_true", help="Run all three fixed initializations")
    args = parser.parse_args(argv)
    try:
        import torch

        torch.set_num_threads(1)
        if args.multi_seed:
            args.out.mkdir(parents=True, exist_ok=False)
            runs = [run_demo(args.out / str(s), seed=s, integrated=args.integrated) for s in SEEDS]
            _save(args.out / "seeds.json", runs)
        else:
            runs = [run_demo(args.out, integrated=args.integrated)]
    except (ImportError, OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    for run in runs:
        print(run["seed"], run["structure"]["id"], run.get("strategy"), " / ".join(run["decisions"]))
    return 0 if all(r["decisions"] == ["ACTIVE", "ACTIVE", "REJECTED"] for r in runs) else 3


if __name__ == "__main__":
    raise SystemExit(main())
