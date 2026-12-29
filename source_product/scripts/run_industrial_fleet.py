"""Run the offline synthetic fleet example from the source root via python -m."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
from contextlib import closing
from tempfile import TemporaryDirectory

from examples.industrial_phm.make_fleet import make_fleet
from phm_design.industrial import ModelRegistry, evaluate_events, write_increment
from phm_design.industrial_contracts.json_io import read_json
from .render_industrial_replay import render as replay_html
from .render_industrial_update import render as review_html


def run_demo(out, *, integrated=False):
    """Use separate validation devices each round. Never open the truth to train."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    fleet = out / "fleet"
    make_fleet(fleet)

    def save(name, obj):
        with (out / (name + ".json")).open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        return obj

    registry = ModelRegistry(out / "fleet.db")
    options = dict(backend="torch_like", covariance=True, localization="dor") if integrated else {}
    base = save("base", registry.register(fleet / "base", policy=read_json(fleet / "policy.json"),
                                         activate_if_passed=True, **options))
    run = read_json(fleet / "next/run.json")
    csv = fleet / "next/observations.csv"
    save("screen", registry.screen(run, csv, expected_active=base["version"]))
    # Generate the exact batch format a data steward can provide for subsequent updates.
    for before, after in (("base", "next"), ("next", "bad")):
        write_increment(fleet / before, fleet / after, out / (after + "-incoming"))
    updated = save("next", registry.update(out / "next-incoming", activate_if_passed=True,
                                           expected_active=base["version"]))
    bad = save("bad", registry.update(out / "bad-incoming", activate_if_passed=True,
                                     expected_active=updated["version"]))
    save("status", registry.status())
    replay = save("replay", registry.replay(run, csv, embargo_seconds=3600,
                                            expected_active=updated["version"]))
    truth = read_json(fleet / "next/event-truth.json")
    save("events", evaluate_events(replay, truth))
    (out / "replay.html").write_text(replay_html(replay, truth=truth), encoding="utf-8")
    (out / "review.html").write_text(review_html([base, updated, bad]), encoding="utf-8")
    # Exercise restoration on a consistent backup so the usable fleet remains updated.
    with TemporaryDirectory() as tmp:
        backup = ModelRegistry(Path(tmp) / "rollback.db")
        with closing(sqlite3.connect(registry.path)) as src, closing(sqlite3.connect(backup.path)) as dest:
            src.backup(dest)
        save("rollback-on-copy", backup.rollback(expected_active=updated["version"]))
    return [base["decision"], updated["decision"], bad["decision"]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="A new demo directory")
    parser.add_argument("--integrated", action="store_true", help="Require DOR and torch_like")
    args = parser.parse_args(argv)
    try:
        print(" / ".join(run_demo(args.out, integrated=args.integrated)))
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
