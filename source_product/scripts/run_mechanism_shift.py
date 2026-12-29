"""Freeze and independently evaluate the P5 thermal shift study."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import platform

import numpy as np
import torch

from examples.mechanism.thermal_shift import TRAIN_IDS, VALIDATION_IDS, device, knowledge, profile
from phm_design.io import read_json, seal, sha_file, verify, write_json
from phm_design.mechanism_calibration import calibrate, fit_reference
from phm_design.mechanism_selection import common_selection, select_components
from scripts.mechanism_trials import CAP, LR, SEEDS, STEPS, WIDTH, check_state, predict
from scripts.mechanism_shift_trials import (
    ARMS, GRID, SPACES, build, evaluate_models, fit, select_trials, transform,
)


_SCHEMA = "phm.autogen.thermal-shift.v1"
_FILES = ["study.json"] + [f"{a}-{s}.pt" for a, s in product(ARMS, SEEDS)]
_LIMITS = {"max_parameters": 3_000_000, "max_latency_ms": 100.0}
_COUNTS = dict(B=162, D=162, E=162, refit=18)


def protocol():
    if (len(TRAIN_IDS) != 6 or len(VALIDATION_IDS) != 6
            or len(set(TRAIN_IDS + VALIDATION_IDS)) != 12):
        raise ValueError("INVALID_SPLIT")
    root = Path(__file__).resolve().parents[1]
    files = ["docs/MECHANISM_P5_PROTOCOL_CN.md", "examples/mechanism/thermal_shift.py",
             "examples/mechanism/thermal_study.py", "scripts/run_mechanism_shift.py",
             "scripts/mechanism_shift_trials.py", "scripts/mechanism_trials.py",
             "src/phm_design/io.py"]
    files += ["src/phm_design/mechanism_" + n + ".py" for n in
              ("calibration", "selection", "network", "component", "components", "torch_components")]
    files += ["src/phm_design/mechanism/" + n + ".py" for n in
              ("__init__", "equations", "statistics", "workflow", "graph", "protocol")]
    sources = {n: sha256((root / n).read_text(encoding="utf-8").encode()).hexdigest() for n in files}
    return dict(train=list(TRAIN_IDS), validation=list(VALIDATION_IDS), seeds=list(SEEDS),
                steps=STEPS, width=WIDTH, parameter_cap=CAP, learning_rate=LR, optimizer="Adam",
                batch="full", threads=1, device="cpu", sources=sources,
                grid={k: list(v) for k, v in GRID.items()})


def load(names, previous=()):
    seen = set(previous)
    groups, hashes = {}, []
    for name in names:
        x, y = device(name)
        if (name in groups or x.shape != (32, 16, 5) or x.dtype != np.float32
                or not np.isfinite(x).all() or y.shape != (32,) or y.dtype != np.int64
                or not np.array_equal(np.sort(y), np.repeat([0, 1], 16))):
            raise ValueError("INVALID_THERMAL_GROUP")
        for cycle in x:
            h = sha256(cycle.astype("<f4", copy=False).tobytes()).hexdigest()
            if h in seen:
                raise ValueError("DUPLICATE_CYCLE")
            seen.add(h)
            hashes.append(h)
        groups[name] = (x, y)
    return groups, hashes


def select(groups):
    if set(groups) != set(TRAIN_IDS):
        raise ValueError("TRAIN_DEVICES_REQUIRED")
    card = knowledge()
    ids = [c["id"] for c in card["channels"]]
    units = [c["unit"] for c in card["channels"]]
    plans = {}
    for name, (x, _) in groups.items():
        segments = np.repeat(np.arange(len(x)), x.shape[1])
        sample = (ids, units, np.concatenate(x), segments, len(segments), name)
        plan = select_components(card, sample, task="classification", data_role="TRAIN",
                                 resource_limits=_LIMITS)
        if plan["input_channels"] != ["T_in", "T_out", "delta", "backup", "run"]:
            raise ValueError("UNEXPECTED_CHANNEL_ORDER")
        plans[name] = plan
    return plans


def pool(groups, plans, held=None):
    if held is not None and held not in TRAIN_IDS:
        raise ValueError("UNKNOWN_TRAIN_FOLD")
    members = {k: groups[k] for k in TRAIN_IDS if k != held}
    plan = common_selection({k: plans[k] for k in members})
    ref = fit_reference(members)
    fold = dict(reference=ref, plan=plan)
    x, y = [torch.from_numpy(np.concatenate([g[i] for g in members.values()])) for i in (0, 1)]
    inputs = dict(raw=x, calibrated=calibrate(x, ref))
    for kind, tensor in inputs.items():
        values = tensor.numpy().astype(np.float64)
        scale = values.std((0, 1))
        if (scale <= 0).any():
            raise ValueError("CONSTANT_COLUMN")
        fold[kind] = dict(mean=values.mean((0, 1)).tolist(), scale=scale.tolist())
    return fold, inputs, y


def adjusted(group, reference):
    x, y = group
    return calibrate(torch.from_numpy(x), reference).numpy(), y


def freeze(out):
    settings = protocol()
    out.mkdir(parents=True, exist_ok=False)
    groups, hashes = load(TRAIN_IDS)
    plans = select(groups)
    trials = {arm: {n: [] for n in space} for arm, space in SPACES.items()}
    folds = {}
    for held in TRAIN_IDS:
        fold, inputs, y = pool(groups, plans, held)
        folds[held] = fold
        test = dict(raw=groups[held], calibrated=adjusted(groups[held], fold["reference"]))
        for arm, space in SPACES.items():
            for name, seed in product(space, SEEDS):
                model, record = fit(arm, name, fold, inputs, y, seed)
                prediction = predict(model, held, test[transform(arm)])
                trials[arm][name].append({**record, **prediction})
        print("Completed TRAIN fold", held, flush=True)
    selection = select_trials(trials, TRAIN_IDS)
    final, inputs, y = pool(groups, plans)
    refits = {}
    for arm, seed in product(ARMS, SEEDS):
        name = selection["selected"][arm]
        model, record = fit(arm, name, final, inputs, y, seed)
        path = f"{arm}-{seed}.pt"
        torch.save(model.state_dict(), out / path)
        refits[path] = dict(**record, topology=model.topology, transform=transform(arm))
    counts = {a: sum(map(len, space.values())) for a, space in trials.items()}
    counts["refit"] = len(refits)
    if counts != _COUNTS or settings != protocol():
        raise ValueError("INCOMPLETE_OR_CHANGED_EXPERIMENT")
    study = dict(schema=_SCHEMA, role="TRAIN", protocol=settings, knowledge=knowledge(),
                 versions=dict(python=platform.python_version(), torch=str(torch.__version__),
                               numpy=np.__version__), devices=plans, cycle_sha256=hashes,
                 folds=folds, trials=trials, selection=selection, refits=refits, final=final,
                 fit_counts=counts, production_approved=False)
    write_json(out / "study.json", study)
    seal(out, _FILES)
    return sha_file(out / "manifest.json")


def restore(frozen, expected):
    """Fail before opening the holdout, including for untrusted or stale selection records."""
    anchor = sha_file(frozen / "manifest.json")
    if not expected or anchor != expected:
        raise ValueError("EXPECTED_DIGEST_MISMATCH")
    if set(verify(frozen)) != set(_FILES):
        raise ValueError("INCOMPLETE_FREEZE")
    study = read_json(frozen / "study.json")
    if (study["schema"] != _SCHEMA or study["role"] != "TRAIN"
            or study["protocol"] != protocol() or study["fit_counts"] != _COUNTS
            or study["knowledge"] != knowledge() or set(study["folds"]) != set(TRAIN_IDS)
            or study["selection"] != select_trials(study["trials"], TRAIN_IDS)):
        raise ValueError("FROZEN_STUDY_MISMATCH")
    # Recompute TRAIN-only evidence and transforms, without optimizing a network.
    groups, hashes = load(TRAIN_IDS)
    plans = select(groups)
    if hashes != study["cycle_sha256"] or plans != study["devices"]:
        raise ValueError("TRAIN_SOURCE_MISMATCH")
    for held in (*TRAIN_IDS, None):
        stored = study["final"] if held is None else study["folds"][held]
        if pool(groups, plans, held)[0] != stored:
            raise ValueError("FROZEN_FOLD_MISMATCH")
    for space in study["trials"].values():
        for rows in space.values():
            if any(r["y"] != groups[r["device"]][1].tolist() for r in rows):
                raise ValueError("TRAIN_LABEL_MISMATCH")
    models = {}
    for arm, seed in product(ARMS, SEEDS):
        path = f"{arm}-{seed}.pt"
        receipt = study["refits"][path]
        name = study["selection"]["selected"][arm]
        model, count = build(arm, name, study["final"])
        if (receipt["candidate"] != name or receipt["seed"] != seed or receipt["steps"] != STEPS
                or receipt["parameters"] != count or receipt["topology"] != model.topology
                or receipt["transform"] != transform(arm)):
            raise ValueError("FROZEN_TOPOLOGY_MISMATCH")
        state = torch.load(frozen / path, map_location="cpu", weights_only=True)
        for key in ("mean", "scale"):
            if not torch.equal(state[key], getattr(model, key)):
                raise ValueError("FROZEN_TRANSFORM_MISMATCH")
        model.load_state_dict(state, strict=True)
        check_state(model)
        models[arm, seed] = model.eval()
    return study, models


def evaluate(frozen, out, expected):
    study, models = restore(frozen, expected)
    out.mkdir(parents=True, exist_ok=False)
    groups, hashes = load(VALIDATION_IDS, study["cycle_sha256"])
    transformed = {k: adjusted(g, study["final"]["reference"]) for k, g in groups.items()}
    results = evaluate_models(models, study, groups, transformed, {k: profile(k) for k in groups})
    write_json(out / "validation.json", dict(
        schema=_SCHEMA, role="VALIDATION", frozen_sha256=expected, cycle_sha256=hashes,
        selected=study["selection"]["selected"], fit_count=0, production_approved=False, **results))
    seal(out, ["validation.json"])
    return sha_file(out / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze").add_argument("--out", type=Path, required=True)
    for name in ("check", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--frozen", type=Path, required=True)
        command.add_argument("--expected-sha256", required=True)
        if name == "evaluate":
            command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "freeze":
        print("TRAIN manifest SHA-256", freeze(args.out))
    elif args.command == "check":
        _, models = restore(args.frozen, args.expected_sha256)
        print("Restored", len(models), "models without accessing VALIDATION")
    else:
        print("VALIDATION manifest SHA-256", evaluate(args.frozen, args.out, args.expected_sha256))


if __name__ == "__main__":
    main()
