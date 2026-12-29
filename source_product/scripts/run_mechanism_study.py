"""P4 synthetic thermal study. Run freeze before the separate evaluate command."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import platform

import numpy as np
import torch

from examples.mechanism.thermal_study import TRAIN_IDS, VALIDATION_IDS, device, knowledge
from phm_design.io import read_json, seal, sha_file, verify, write_json
from phm_design.mechanism_selection import common_selection, select_components
from scripts.mechanism_trials import (
    CAP, DATA, DROPS, FIXED, FULL, LR, SEEDS, STEPS, WIDTH, build, check_state, compare,
    fit, paired, predict, rank, summarize,
)


_SCHEMA = "phm.autogen.thermal-study.v1"
_LIMITS = {"max_parameters": 3_000_000, "max_latency_ms": 100.0}
_ARMS = ("A", "B", "C", "D")
_FILES = ["study.json"] + [f"{a}-{s}.pt" for a, s in product(_ARMS, SEEDS)]


def protocol():
    # Normalize line endings for replay on Windows.
    root = Path(__file__).resolve().parents[1]
    names = ["scripts/run_mechanism_study.py", "scripts/mechanism_trials.py",
             "examples/mechanism/thermal_study.py", "docs/MECHANISM_P4_PROTOCOL_CN.md",
             "src/phm_design/mechanism_network.py", "src/phm_design/mechanism_torch_components.py",
             "src/phm_design/mechanism_selection.py", "src/phm_design/mechanism_component.py",
             "src/phm_design/mechanism_components.py", "src/phm_design/io.py"]
    names.extend("src/phm_design/mechanism/" + n + ".py"
                 for n in ("__init__", "workflow", "graph", "equations", "statistics", "protocol"))
    sources = {n: sha256((root / n).read_text(encoding="utf-8").encode()).hexdigest() for n in names}
    return dict(train=list(TRAIN_IDS), validation=list(VALIDATION_IDS), seeds=list(SEEDS),
                steps=STEPS, width=WIDTH, parameter_cap=CAP, learning_rate=LR,
                optimizer="Adam", batch="full", threads=1, device="cpu", sources=sources)


def load_devices(names, previous=()):
    seen = set(previous)
    groups, fingerprints = {}, []
    for name in names:
        x, y = device(name)
        if (name in groups or x.shape != (24, 16, 5) or x.dtype != np.float32
                or y.shape != (24,) or y.dtype != np.int64 or not np.isfinite(x).all()
                or not np.array_equal(np.sort(y), np.repeat([0, 1], 12))):
            raise ValueError("INVALID_DEVICE_COHORT")
        for cycle in x:
            fingerprint = sha256(cycle.astype("<f4", copy=False).tobytes()).hexdigest()
            if fingerprint in seen:
                raise ValueError("DUPLICATE_CYCLE")
            seen.add(fingerprint)
            fingerprints.append(fingerprint)
        groups[name] = x, y
    return groups, fingerprints


def select(groups):
    card = knowledge()
    ids = [c["id"] for c in card["channels"]]
    units = [c["unit"] for c in card["channels"]]
    plans = {}
    for name, (x, _) in groups.items():
        segments = np.repeat(np.arange(len(x)), x.shape[1])
        sample = (ids, units, np.concatenate(x), segments, len(segments), name)
        plans[name] = select_components(card, sample, task="classification",
                                        data_role="TRAIN", resource_limits=_LIMITS)
        if plans[name]["input_channels"] != ids:
            raise ValueError("UNEXPECTED_CHANNEL_ORDER")
    return plans


def pool(groups, plans, held=None):
    members = [name for name in TRAIN_IDS if name != held]
    plan = common_selection({name: plans[name] for name in members})
    x, y = [np.concatenate([groups[name][i] for name in members]) for i in (0, 1)]
    mean = x.mean((0, 1), dtype=np.float64)
    scale = x.std((0, 1), dtype=np.float64)
    if (scale <= 0).any():
        raise ValueError("CONSTANT_TRAIN_COLUMN")
    fold = dict(plan=plan, mean=mean.tolist(), scale=scale.tolist())
    return fold, torch.from_numpy(x), torch.from_numpy(y)


def choose(trials):
    if len(DATA) != 9 or len(DROPS) != 9 or set(trials) != set(DATA) | set(DROPS):
        raise ValueError("INCOMPLETE_SEARCH")
    scores = {n: summarize(rows, TRAIN_IDS) for n, rows in trials.items()}
    ranking = {k: rank({n: scores[n] for n in candidates})
               for k, candidates in (("B", DATA), ("D", DROPS))}
    selected = dict(A=FIXED, B=ranking["B"][0], C=FULL, D=ranking["D"][0])
    ablations = {n: dict(removed=list(dropped), **paired(trials[FULL], trials[n]))
                 for n, dropped in DROPS.items() if dropped}
    return dict(scores=scores, ranking=ranking, selected=selected, full_minus_drop=ablations)


def check_split():
    if (len(TRAIN_IDS) != 4 or len(VALIDATION_IDS) != 3
            or len(set(TRAIN_IDS + VALIDATION_IDS)) != 7):
        raise ValueError("DEVICE_SPLIT_OVERLAP")


def freeze(out):
    """All per-device evidence is local, so it can be cached across inner folds."""
    check_split()
    out.mkdir(parents=True, exist_ok=False)
    settings = protocol()
    groups, fingerprints = load_devices(TRAIN_IDS)
    plans = select(groups)
    folds = {}
    trials = {n: [] for n in (*DATA, *DROPS)}
    for held in TRAIN_IDS:
        fold, x, y = pool(groups, plans, held)
        folds[held] = fold
        for name, seed in product(trials, SEEDS):
            model, receipt = fit(name, fold, x, y, seed)
            trials[name].append({**receipt, **predict(model, held, groups[held])})
        print("TRAIN fold complete:", held, flush=True)

    selection = choose(trials)
    final, x, y = pool(groups, plans)
    refits = {}
    for arm, seed in product(_ARMS, SEEDS):
        name = selection["selected"][arm]
        model, receipt = fit(name, final, x, y, seed)
        path = f"{arm}-{seed}.pt"
        torch.save(model.state_dict(), out / path)
        refits[path] = dict(**receipt, topology=model.topology)
    counts = {k: sum(len(trials[n]) for n in space) for k, space in (("B", DATA), ("D", DROPS))}
    counts["refit"] = len(refits)
    if counts != dict(B=108, D=108, refit=12):
        raise ValueError("INCOMPLETE_TRIALS")
    study = dict(schema=_SCHEMA, role="TRAIN", protocol=settings, production_approved=False,
                 versions=dict(torch=str(torch.__version__), numpy=np.__version__, python=platform.python_version()),
                 fit_counts=counts, cycle_sha256=fingerprints, knowledge=knowledge(), devices=plans,
                 folds=folds, trials=trials, selection=selection, final=final, refits=refits)
    write_json(out / "study.json", study)
    seal(out, _FILES)
    return sha_file(out / "manifest.json")


def restore(frozen, expected=None):
    """Verify all twelve frozen models and training decisions before loading any holdout."""
    check_split()
    anchor = sha_file(frozen / "manifest.json")
    if expected is not None and anchor != expected:
        raise ValueError("EXPECTED_DIGEST_MISMATCH")
    if set(verify(frozen)) != set(_FILES):
        raise ValueError("INCOMPLETE_FREEZE")
    study = read_json(frozen / "study.json")
    if (study["schema"] != _SCHEMA or study["role"] != "TRAIN" or study["protocol"] != protocol()
            or set(study["devices"]) != set(TRAIN_IDS) or len(study["cycle_sha256"]) != 96
            or len(set(study["cycle_sha256"])) != 96 or study["knowledge"] != knowledge()
            or study["selection"] != choose(study["trials"])
            or study["final"]["plan"] != common_selection(study["devices"])):
        raise ValueError("FROZEN_STUDY_MISMATCH")
    models = {}
    for arm, seed in product(_ARMS, SEEDS):
        path = f"{arm}-{seed}.pt"
        receipt = study["refits"][path]
        name = study["selection"]["selected"][arm]
        model, count = build(name, study["final"])
        if (receipt["candidate"] != name or receipt["seed"] != seed
                or receipt["parameters"] != count or receipt["topology"] != model.topology):
            raise ValueError("FROZEN_TOPOLOGY_MISMATCH")
        state = torch.load(frozen / path, map_location="cpu", weights_only=True)
        for key in ("mean", "scale"):
            if not torch.equal(state[key], getattr(model, key)):
                raise ValueError("FROZEN_TRANSFORM_MISMATCH")
        model.load_state_dict(state, strict=True)
        check_state(model)
        models[arm, seed] = model.eval()
    return anchor, study, models


def evaluate(frozen, out, expected=None):
    anchor, study, models = restore(frozen, expected)
    out.mkdir(parents=True, exist_ok=False)
    groups, fingerprints = load_devices(VALIDATION_IDS, study["cycle_sha256"])
    rows = {a: [] for a in _ARMS}
    for (arm, seed), model in models.items():
        count = study["refits"][f"{arm}-{seed}.pt"]["parameters"]
        for name, group in groups.items():
            rows[arm].append(dict(seed=seed, parameters=count, **predict(model, name, group)))
    scores = {a: summarize(r, VALIDATION_IDS) for a, r in rows.items()}
    primary = {**compare(scores["D"], scores["B"]), **paired(rows["D"], rows["B"])}
    result = dict(schema=_SCHEMA, role="VALIDATION", frozen_sha256=anchor, fit_count=0,
                  selected=study["selection"]["selected"], cycle_sha256=fingerprints, scores=scores,
                  predictions=rows, D_minus_B=primary, D_minus_C=paired(rows["D"], rows["C"]),
                  production_approved=False)
    write_json(out / "validation.json", result)
    seal(out, ["validation.json"])
    return sha_file(out / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze").add_argument("--out", type=Path, required=True)
    validation = commands.add_parser("evaluate")
    validation.add_argument("--frozen", type=Path, required=True)
    validation.add_argument("--out", type=Path, required=True)
    validation.add_argument("--expected-sha256")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "freeze":
        anchor = freeze(args.out)
    else:
        anchor = evaluate(args.frozen, args.out, args.expected_sha256)
    print("manifest sha256:", anchor)


if __name__ == "__main__":
    main()
