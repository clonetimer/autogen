"""Exploratory TRAIN-only adaptation budgets and inference-time sensor gain stress."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import torch

from examples.industrial_phm.make_transfer import make_transfer
from phm_design.industrial import design_project
from phm_design.industrial.neural_fit import load_predictor
from phm_design.industrial.neural_search import (
    MAX_FITS, fold_metrics, prepare_data, summarize_folds, timed_fit,
)
from phm_design.industrial.telemetry import load_records, require
from phm_design.industrial_contracts import compile_source_plan
from phm_design.industrial_contracts.contracts import _fingerprint
from phm_design.industrial_contracts.json_io import read_json
from .run_industrial_transfer import CONFIG, SEEDS


STEPS = (1, 3, 10, 32)
GAINS = (1.0, 0.5, 2.0)
STRATEGIES = ("frozen", "scratch")


def _targets(root, model):
    """Only new TRAIN devices are eligible for target folds."""
    train = read_json(root / "train.json")
    compile_source_plan(model._equipment, train, model._trial)
    prefix = model._train["records"]
    require(train["records"][:len(prefix)] == prefix, "PROBE_SOURCE_MISMATCH")
    rows = train["records"][len(prefix):]
    require({r["physical_id"] for r in rows}.isdisjoint(r["physical_id"] for r in prefix),
            "PROBE_SOURCE_DEVICE_REUSED")
    windows = load_records(root / "train", rows, **model._params)
    require(model._train_signals.isdisjoint(w.signal_sha256 for w in windows.values()),
            "PROBE_SOURCE_SIGNAL_REUSED")
    return prepare_data(rows, {k: w.values for k, w in windows.items()}, model._trial)


def _probe_seed(fleet, seed):
    trial_path = fleet / "base/trial.json"
    trial = read_json(trial_path)
    trial["budget"]["seed"] = seed
    trial_path.write_text(json.dumps(trial), encoding="utf-8")
    model, receipt = design_project(fleet / "base", neural=CONFIG)
    parent = model._network
    x, y, devices = _targets(fleet / "next", model)
    groups = sorted(set(devices))
    source_calls = receipt["diagnostic_fit_calls"]
    planned = len(groups) * len(STEPS) * len(STRATEGIES)
    require(len(groups) >= 2 and source_calls + planned <= MAX_FITS, "PROBE_FIT_BUDGET")
    require(all({label for d, label in zip(devices, y, strict=True) if d == g} == {0, 1}
                for g in groups), "PROBE_BOTH_CLASSES")
    scores = defaultdict(list)
    calls = 0
    for device in groups:
        train = [i for i, d in enumerate(devices) if d != device]
        held = [i for i, d in enumerate(devices) if d == device]
        truth = [y[i] for i in held]
        tests = {gain: [[[gain * v for v in row] for row in x[i]] for i in held]
                 for gain in GAINS}

        def assess(strategy, steps, artifact):
            # Reuse exactly one fitted model at all gains. Never refit a scaler on held data.
            predict = load_predictor(artifact)
            for gain, samples in tests.items():
                fold = fold_metrics(device, truth, predict(samples))
                scores[strategy, steps, gain].append({
                    **fold, "artifact_sha256": artifact["artifact_sha256"],
                    "target_fit_devices": [d for d in groups if d != device] if steps else [],
                    "target_fit_windows": len(train) if steps else 0,
                })

        assess("source_only", 0, parent)
        for steps in STEPS:
            for strategy in STRATEGIES:
                frozen = strategy == "frozen"
                artifact = timed_fit(
                    parent["spec"], [x[i] for i in train], [y[i] for i in train], trial,
                    seed=seed, steps=steps, learning_rate=CONFIG["learning_rate"],
                    initial=parent if frozen else None, freeze_encoder=frozen,
                )
                calls += 1
                assess(strategy, steps, artifact)

    require(calls == planned, "PROBE_FIT_COUNT")
    return {
        "seed": seed, "structure": parent["spec"],
        "source_selection_sha256": receipt["selection_sha256"],
        "source_artifact_sha256": parent["artifact_sha256"],
        "target_sha256": _fingerprint([x, y, devices]),
        "source_diagnostic_fits": source_calls, "target_diagnostic_fits": calls,
        "diagnostic_fits": source_calls + calls, "diagnostic_fit_limit": MAX_FITS,
        "separate_source_health_fits": receipt["health_selection_fit_calls"],
        "rows": [{"strategy": strategy, "steps": steps, "gain": gain,
                  **summarize_folds(folds), "folds": folds}
                 for (strategy, steps, gain), folds in scores.items()],
    }


def _summary(runs):
    by_condition = defaultdict(list)
    for run in runs:
        for row in run["rows"]:
            by_condition[row["strategy"], row["steps"], row["gain"]].append(row)
    summary = []
    for (strategy, steps, gain), rows in by_condition.items():
        aggregate = {"strategy": strategy, "steps": steps, "gain": gain}
        for metric in ("worst_endpoint", "macro_balanced_accuracy"):
            values = [row[metric] for row in rows]
            aggregate[metric] = {"mean": fmean(values), "min": min(values), "max": max(values)}
        summary.append(aggregate)
    return summary


def probe():
    with TemporaryDirectory() as tmp:
        fleet = Path(tmp) / "fleet"
        make_transfer(fleet)
        runs = [_probe_seed(fleet, seed) for seed in SEEDS]
    return {
        "schema": "phm.autogen.transfer_probe.v1", "scope": "TRAIN_ONLY",
        "synthetic": True, "exploratory": True, "independent_validation": False,
        "production_approved": False, "used_for_selection": False,
        "protocol": "LEAVE_ONE_TARGET_TRAIN_DEVICE_OUT",
        "gain_application": "MULTIPLY_HELD_RAW_WAVEFORM_BEFORE_NORMALIZATION",
        "limitations": [
            "Post-hoc sensitivity analysis after the main synthetic study.",
            "Seeds repeat initializations on the same devices and signals.",
            "Target steps exclude source pretraining. Frozen uses the source scaler.",
            "Gain stress reuses each held window. No independent field data.",
        ],
        "torch": str(torch.__version__), "config": CONFIG, "seeds": list(SEEDS),
        "runs": runs, "summary": _summary(runs),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New JSON report path")
    args = parser.parse_args(argv)
    try:
        if args.out.exists() or args.out.is_symlink():
            parser.error(f"Refusing to overwrite {args.out}")
        torch.set_num_threads(1)
        data = json.dumps(probe(), indent=2, allow_nan=False)
        with args.out.open("x", encoding="utf-8", newline="\n") as out:
            out.write(data + "\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"TRAIN_ONLY · {len(SEEDS)} seeds · {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
