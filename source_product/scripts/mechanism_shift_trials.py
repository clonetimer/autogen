"""Restricted P5 topology grid, paired training and frozen scoring."""
from __future__ import annotations

from itertools import product
from time import perf_counter

import torch
from torch import nn

from phm_design.io import digest
from phm_design.mechanism_calibration import tail_means
from phm_design.mechanism_network import build_classifier
from scripts.mechanism_trials import (
    CAP, DATA, FIXED, LR, SCORES, STEPS, WIDTH, DataOnly, _averages, check_state, compare,
    metrics, paired, predict, rank, summarize,
)

_CORE = ("differentiable_physics", "physics_residual_learner", "conditional_state_transition")
_GRAPH, _SHARED = "equipment_topology_gnn", "shared_group_encoder"
_FAST = (FIXED, "multiscale_temporal")
_TEMPORAL = {"all": (*_FAST, "slow_dynamics_ssm"), "fast": _FAST, "local": (FIXED,)}
_PORTS = {"both": (_GRAPH, _SHARED), "graph": (_GRAPH,), "shared": (_SHARED,)}
GRID = {t + "_" + p: (*_CORE, *times, *ports)
        for (t, times), (p, ports) in product(_TEMPORAL.items(), _PORTS.items())}
SPACES = {"B": tuple(DATA), "D": tuple(GRID), "E": tuple(GRID)}
ARMS = ("A", "B", "C", "D", "M", "E")


def transform(arm):
    if arm not in ARMS:
        raise ValueError("UNKNOWN_ARM")
    return "calibrated" if arm in ("E", "M") else "raw"


def build(arm, name, fold):
    stats = fold[transform(arm)]
    if arm in ("A", "B"):
        if name not in DATA or (arm == "A" and name != FIXED):
            raise ValueError("INVALID_DATA_CANDIDATE")
        model = DataOnly(DATA[name], **stats)
    else:
        if name not in GRID or (arm == "C" and name != "all_both"):
            raise ValueError("INVALID_MECHANISM_CANDIDATE")
        plan = fold["plan"].copy()
        plan.pop("plan_sha256")
        required = set(GRID[name])
        plan["candidates"] = [r for r in plan["candidates"] if r["component_id"] in required]
        plan["plan_sha256"] = digest(plan)
        model = build_classifier(plan, classes=2, hidden_size=WIDTH, **stats)
        if {r["component_id"] for r in model.topology["branches"]} != required:
            raise ValueError("INCOMPLETE_P5_TOPOLOGY")
    count = sum(p.numel() for p in model.parameters())
    if count > CAP:
        raise ValueError("PARAMETER_LIMIT")
    return model, count


def fit(arm, name, fold, inputs, y, seed):
    torch.manual_seed(seed)
    model, count = build(arm, name, fold)
    x = inputs[transform(arm)]
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    start = perf_counter()
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y)
        if not torch.isfinite(loss):
            raise ValueError("NONFINITE_LOSS")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
    elapsed = perf_counter() - start
    check_state(model)
    return model.eval(), dict(candidate=name, seed=seed, steps=STEPS, parameters=count,
                              seconds=elapsed, last_train_loss=loss.item())


def select_trials(trials, devices):
    if (set(trials) != set(SPACES)
            or any(set(trials[k]) != set(space) for k, space in SPACES.items())):
        raise ValueError("INCOMPLETE_SEARCH")
    scores = {}
    truth = {}
    for arm, space in trials.items():
        scores[arm] = {}
        for name, rows in space.items():
            scores[arm][name] = summarize(rows, devices)
            for r in rows:
                if (r["candidate"] != name or r["steps"] != STEPS or r["parameters"] > CAP
                        or truth.setdefault(r["device"], r["y"]) != r["y"]
                        or metrics(r["y"], r["pred"]) != {k: r[k] for k in (*SCORES, "tn", "fp", "fn", "tp")}):
                    raise ValueError("INCONSISTENT_INNER_RECEIPT")
    ranking = {k: rank(v) for k, v in scores.items()}
    selected = dict(A=FIXED, B=ranking["B"][0], C="all_both", D=ranking["D"][0],
                    M=ranking["D"][0], E=ranking["E"][0])
    return dict(scores=scores, ranking=ranking, selected=selected)


def rule(name, group, reference):
    x, y = group
    values = tail_means(torch.from_numpy(x))
    pred = (values > reference["reference_interval_95_k"][1]).long().tolist()
    return dict(device=name, y=y.tolist(), pred=pred, parameters=0,
                tail_mean_k=values.tolist(), **metrics(y.tolist(), pred))


def describe(rows, devices):
    scores = {arm: summarize(rows[arm], devices) for arm in ARMS}
    simple = rows["H"]
    if [r["device"] for r in simple] != list(devices):
        raise ValueError("INCOMPLETE_RULE_COHORT")
    by_device = {r["device"]: {k: r[k] for k in SCORES} for r in simple}
    scores["H"] = dict(**_averages(simple), by_device=by_device,
                       worst_device_f1=min(r["macro_f1"] for r in simple), parameters=0)
    return scores


def evaluate_models(models, study, groups, adjusted, profiles):
    rows = {arm: [] for arm in ARMS}
    for (arm, seed), model in models.items():
        source = adjusted if transform(arm) == "calibrated" else groups
        for device, group in source.items():
            count = study["refits"][f"{arm}-{seed}.pt"]["parameters"]
            rows[arm].append(dict(seed=seed, parameters=count, **predict(model, device, group)))
    rows["H"] = [rule(d, g, study["final"]["reference"]) for d, g in groups.items()]
    scores = describe(rows, tuple(groups))
    strata = {}
    for label in sorted(set(profiles.values())):
        subset = tuple(d for d in groups if profiles[d] == label)
        strata[label] = describe({a: [r for r in rr if r["device"] in subset]
                                  for a, rr in rows.items()}, subset)
    comparisons = {}
    for left, right in (("E", "B"), ("E", "D"), ("M", "D"), ("E", "M"), ("E", "H")):
        change = compare(scores[left], scores[right])
        if right != "H":
            change.update(paired(rows[left], rows[right]))
        comparisons[left + "_minus_" + right] = change
    alerts = {}
    for arm, records in rows.items():
        hits = {}
        for r in records:
            for i, (y, h) in enumerate(zip(r["y"], r["pred"])):
                if h > y:
                    key = (r["device"], i)
                    hits[key] = hits.get(key, 0) + 1
        alerts[arm] = [dict(device=d, cycle_index=i, count=count) for (d, i), count in sorted(hits.items())]
    return dict(predictions=rows, scores=scores, profiles=profiles, strata=strata,
                false_alarms=alerts, comparisons=comparisons,
                supported=all(comparisons[k]["supported"] for k in ("E_minus_B", "E_minus_D")))
