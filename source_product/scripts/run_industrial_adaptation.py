"""Run the unlabeled pump adaptation trial or a paired gain and seed matrix.

Every gain reuses the same synthetic devices and underlying waveforms.
Seeds vary model initialization, without adding independent observations.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from examples.industrial_phm.make_adaptation import make_adaptation
from phm_design.industrial import ModelRegistry, evaluate_events, write_increment
from phm_design.industrial_contracts.json_io import read_json
from .render_industrial_replay import render as replay_html
from .render_industrial_update import render as review_html
from .run_industrial_transfer import CONFIG as TRANSFER_CONFIG, SEEDS, _save


CONFIG = {**TRANSFER_CONFIG, "spectral_fusion": True}
GAINS = (0.5, 1.0, 2.0)


def _summarize(result, report, prefix):
    """Summarize every target control, including controls of rejected proposals."""
    audit = report["transfer_audit"]
    paired = report["gate"]["aggregate"]
    result[prefix + "strategy"] = report["neural"]["study"]["selected_strategy"]
    result[prefix + "controls"] = {key: row["target"] for key, row in audit["controls"].items()}
    result[prefix + "paired_deltas"] = audit["comparisons"]
    result[prefix + "legacy_delta"] = paired["model"]["delta"]
    result[prefix + "legacy_health_delta"] = paired["single_window_health"]["delta"]


def _rollback_copy(out, registry, version):
    with TemporaryDirectory() as tmp:
        backup = ModelRegistry(Path(tmp) / "rollback.db")
        with closing(sqlite3.connect(registry.path)) as src, closing(sqlite3.connect(backup.path)) as dst:
            src.backup(dst)
        _save(out / "rollback-on-copy.json", backup.rollback(expected_active=version))


def run_demo(out, *, integrated=False, seed=SEEDS[0], gain=GAINS[0]):
    """Use a fresh registry for each condition. Open no labels for the sidecar."""
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    fleet = out / "fleet"
    make_adaptation(fleet, gain=gain)
    for snapshot in ("base", "next", "bad"):
        path = fleet / snapshot / "trial.json"
        trial = read_json(path)
        trial["budget"]["seed"] = seed
        _save(path, trial, mode="w")
    _save(out / "neural.json", CONFIG)
    registry = ModelRegistry(out / "fleet.db")
    options = dict(localization="dor", covariance=True) if integrated else {}
    result = {
        "seed": seed, "gain": gain, "integrated": integrated, "torch": str(torch.__version__),
        "synthetic": True, "production_approved": False, "decisions": [], "gate_reasons": {},
        "same_devices_across_gains_and_seeds": True, "independent_matrix_replicates": False,
        "strategy": None, "controls": {}, "paired_deltas": {}, "legacy_delta": None,
        "legacy_health_delta": None, "bad_strategy": None, "bad_controls": {},
        "bad_paired_deltas": {}, "bad_legacy_delta": None, "bad_legacy_health_delta": None,
    }
    reports = []

    def record(name, report):
        reports.append(_save(out / (name + ".json"), report))
        result["decisions"].append(report["decision"])
        result["gate_reasons"][name] = report["gate"]["reasons"]
        return report

    def update(before, name, active):
        incoming = out / (name + "-incoming")
        write_increment(fleet / before, fleet / name, incoming)
        report = record(name, registry.update(
            incoming, unlabeled=fleet / (name + "-unlabeled"),
            activate_if_passed=True, expected_active=active))
        _summarize(result, report, "" if name == "next" else "bad_")
        return report

    base = record("base", registry.register(
        fleet / "base", policy=read_json(fleet / "policy.json"), neural=CONFIG,
        activate_if_passed=True, **options))
    result["structure"] = base["neural"]["study"]["selected_spec"]
    result["structure_id"] = result["structure"]["id"]
    if base["decision"] == "ACTIVE":
        run = read_json(fleet / "next/run.json")
        observations = fleet / "next/observations.csv"
        _save(out / "screen.json", registry.screen(run, observations, expected_active=base["version"]))
        updated = update("base", "next", base["version"])
        if updated["decision"] == "ACTIVE":
            # Restore persisted state through a new registry before the later session.
            restored = ModelRegistry(registry.path)
            replay = _save(out / "replay.json", restored.replay(
                run, observations, embargo_seconds=3600, expected_active=updated["version"]))
            truth = read_json(fleet / "next/event-truth.json")
            _save(out / "events.json", evaluate_events(replay, truth))
            (out / "replay.html").write_text(replay_html(replay, truth=truth), encoding="utf-8")
            _rollback_copy(out, restored, updated["version"])
            update("next", "bad", updated["version"])
    status = _save(out / "status.json", registry.status())
    result["active"] = status["active"]
    (out / "review.html").write_text(review_html(reports), encoding="utf-8")
    return _save(out / "summary.json", result)


def run_matrix(out, *, integrated=False):
    """Keep all nine predetermined conditions, including any early rejection."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    runs = [run_demo(out / str(seed) / f"gain-{gain:.1f}", integrated=integrated,
                     seed=seed, gain=gain)
            for seed in SEEDS for gain in GAINS]
    return _save(out / "matrix.json", runs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--integrated", action="store_true", help="Require DOR and torch_like")
    parser.add_argument("--matrix", action="store_true", help="Run all three gains and three seeds")
    args = parser.parse_args(argv)
    try:
        import torch

        torch.set_num_threads(1)
        runs = (run_matrix(args.out, integrated=args.integrated) if args.matrix
                else [run_demo(args.out, integrated=args.integrated)])
    except (ImportError, OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    for run in runs:
        print(run["seed"], run["gain"], run["structure_id"], run["strategy"],
              " / ".join(run["decisions"]))
    return 0 if args.matrix or runs[0]["decisions"] == ["ACTIVE", "ACTIVE", "REJECTED"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
