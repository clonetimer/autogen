"""Fit comparable contexts, choose on validation and evaluate frozen choices."""
from __future__ import annotations

import numpy as np

from .design import MAX_FIT, MIN_WINDOWS, starts
from .learn import fit_models, fit_ridge, predict


def strategy():
    """Versioned fixed policy. Values used for the neural candidates are passed to fit_models."""
    return dict(schema="phm.autogen.discovery-strategy.v1", split="chronological_60_20_20",
                context_order="row_then_channel", min_windows=MIN_WINDOWS, fit_limit=MAX_FIT,
                sampling="evenly_spaced_window_indices", seeds=[11, 29, 47], steps=48,
                optimizer="adam", learning_rate=0.03, loss="standardized_mse", ensemble="mean",
                ridge_alpha=1.0, network=["dense", "head"], projection="nearest_train_level",
                selection="validation_mae_2pct_over_best_unprojected_simple",
                extra_control="validation_best_simple_including_projection",
                event_selection="validation_brier", test_role="frozen_alternatives_only")


def windows(block, task, ids, *, train=False):
    """Keep target timestamps for interpolation only. Never use clock or segment IDs as predictors."""
    t, x, segments = block
    rows = starts(segments, task)
    if train and len(rows) > MAX_FIT:
        rows = rows[np.linspace(0, len(rows)-1, MAX_FIT, dtype=int)]
    where = rows[:, None] + task["visible_rows"]
    target = rows[:, None] + task["target_rows"]
    j = ids.index(task["channel"])
    cols = [ids.index(k) for k in task["inputs"]]
    context = x[where[:, :, None], cols]
    y = x[target, j]
    control = {}
    if task["kind"] != "cross":
        own = context[:, :, j]
        nleft = 4 if task["kind"] == "masked" else 8
        last = own[:, nleft-1:nleft]
        control["persistence"] = np.broadcast_to(last, y.shape)
        control["history_mean"] = np.broadcast_to(own[:, :nleft].mean(axis=1, keepdims=True), y.shape)
        if task["kind"] == "masked":
            left = t[where[:, 3:4]]
            frac = (t[target]-left)/(t[where[:, 4:5]]-left)
            control["linear_interpolation"] = last + frac*(own[:, 4:5]-last)
        else:
            control["lag2"] = own[:, -2:-1]
    return context.reshape(len(rows), where.shape[1]*len(cols)), y, control


def _subsets(task, ids, groups, entities):
    if task["kind"] != "cross":
        return {"local_ridge": [r*len(ids)+ids.index(task["channel"])
                                for r in range(len(task["visible_rows"]))]}
    cols = task["inputs"]
    subsets = {"peer_affine": [cols.index(task["peer"])]}
    for same, name in ((True, "same_group"), (False, "other_groups")):
        keep = [i for i, k in enumerate(cols) if (groups[k] == groups[task["channel"]]) == same]
        if keep:
            subsets[name] = keep
    if entities:
        entity = entities[task["channel"]]
        paired = [i for i, k in enumerate(cols) if entities[k] == entity]
        if paired:
            subsets["same_entity"] = paired
    return subsets


def fit(block, plan, config, components):
    policy = strategy()
    ids = plan["ids"]
    groups = {k: src["group"] for src in config["sources"] for k in src["channels"]}
    models = {}
    for task in plan["tasks"]:
        a, y, _ = windows(block, task, ids, train=True)
        levels = np.unique(block[1][:, ids.index(task["channel"])]) if task["grid_candidate"] else []
        subsets = _subsets(task, ids, groups, config.get("channel_entities"))
        models[task["id"]] = dict(
            full=fit_models(a, y, components, seeds=policy["seeds"], steps=policy["steps"]),
            controls={k: dict(cols=v, model=fit_ridge(a[:, v], y, components))
                      for k, v in subsets.items()},
            median=float(np.median(y)), levels=list(map(float, levels)),
        )
    return models


def _predictions(model, a, y, control):
    estimates = {**control, "train_median": np.full_like(y, model["median"])}
    for k, sub in model["controls"].items():
        estimates[k] = predict(sub["model"], a[:, sub["cols"]])
    ridge, *seeds = model["full"]
    estimates["ridge"] = predict(ridge, a)
    neural = {m["id"]: predict(m, a) for m in seeds}
    estimates["mlp"] = np.mean(list(neural.values()), axis=0)
    if model["levels"]:
        levels = np.asarray(model["levels"])
        for k, v in list(estimates.items()):
            if k not in ("lag2", "persistence"):
                estimates[k+"_grid"] = levels[np.abs(v[:, :, None]-levels).argmin(axis=-1)]
    return estimates, {k: _mae(y, v) for k, v in neural.items()}


def _mae(y, pred):
    return float(np.abs(y-pred).mean())


_SIMPLE = ("persistence", "lag2", "linear_interpolation", "history_mean", "peer_affine", "train_median")


def _choose(scores):
    candidates = ("local_ridge", "local_ridge_grid", "ridge", "ridge_grid", "mlp", "mlp_grid")
    reference = min((k for k in _SIMPLE if k in scores), key=scores.get)
    learned = min((k for k in candidates if k in scores), key=scores.get)
    # Require both a strict improvement and at least 2% relative validation gain.
    if scores[reference] == 0 or scores[learned] > 0.98*scores[reference]:
        return reference, reference
    return learned, reference


def _metrics(y, model, baseline):
    trial, ref = _mae(y, model), _mae(y, baseline)
    return dict(records=y.size, model_mae=trial, baseline_mae=ref, gain=1-trial/ref if ref else None)


def _conditional(y, pred, last):
    # One-step only. Exact export-level matches are meaningful for quantized records.
    change = y != last
    result = {}
    for label, keep in (("changed", change), ("unchanged", ~change)):
        result[label] = dict(records=int(keep.sum()),
                             mae=_mae(y[keep], pred[keep]) if keep.any() else None,
                             exact=float((y[keep] == pred[keep]).mean()) if keep.any() else None)
    return result


def compare(block, plan, models, *, decisions=None):
    """decisions=None is the only code path that selects. Test cannot re-rank."""
    selecting = decisions is None
    decisions = {} if selecting else decisions
    results, skipped = [], []
    for task in plan["tasks"]:
        key = task["id"]
        if not selecting and key not in decisions:
            skipped.append(dict(id=key, reason="NO_VALIDATED_DECISION"))
            continue
        a, y, controls = windows(block, task, plan["ids"])
        if len(y) < MIN_WINDOWS:
            skipped.append(dict(id=key, reason="SHORT_VALIDATION" if selecting else "SHORT_TEST"))
            continue
        estimates, per_seed = _predictions(models[key], a, y, controls)
        scores = {k: _mae(y, v) for k, v in estimates.items()}
        if selecting:
            chosen, reference = _choose(scores)
            # Extra control only. Give simple methods the same output-level projection.
            alternatives = [k for k in scores if k.removesuffix("_grid") in _SIMPLE]
            matched = min(alternatives, key=scores.get)
            decisions[key] = dict(
                matched_reference=matched, selected=chosen, reference=reference,
                validation_mae=scores[chosen], records=y.size, by_method=scores, neural_seed_mae=per_seed,
                passes_matched_gate=scores[matched] > 0 and scores[chosen] <= 0.98*scores[matched],
            )
            continue
        decision = decisions[key]
        chosen, reference = decision["selected"], decision["reference"]
        pred, base = estimates[chosen], estimates[reference]
        matched = decision["matched_reference"]
        blocks = [_metrics(y[ix], pred[ix], base[ix]) for ix in np.array_split(np.arange(len(y)), 4)]
        results.append(dict(
            id=key, channel=task["channel"], kind=task["kind"], horizon=task["horizon"],
            reason=task["reason"], selected=chosen, reference=reference, windows=len(y),
            validation_mae=decision["validation_mae"], by_method=scores, neural_seed_mae=per_seed,
            matched_control=dict(reference=matched, validation_passed=decision["passes_matched_gate"],
                                 **_metrics(y, pred, estimates[matched])),
            blocks=blocks, **_metrics(y, pred, base)))
        if task["kind"] == "forecast" and task["horizon"] == 1:
            results[-1]["conditional"] = _conditional(y, pred, controls["persistence"])
    if selecting:
        return dict(scope="VALIDATION_ONLY", decisions=decisions, skipped=skipped,
                    rule=strategy()["selection"],
                    ablations=["same_group", "other_groups", "same_entity", "matched_control"])
    return dict(schema="phm.autogen.discovery-assessment.v1", scope="TEST_ONLY",
                block_policy="chronological_equal_window_count", metric="mae", results=results,
                skipped=skipped, production_approved=False)
