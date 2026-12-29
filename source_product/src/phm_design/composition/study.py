"""Device-grouped selection, pinned transfer, and separate frozen-model evaluation."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum, isfinite

from ..io import digest
from .protocol import validate_cards
from .search import _plan, _shortlist, capability_check


def _ordered(rows):
    return sorted(rows, key=lambda r: r["record_id"])


def _evidence(rows, values):
    return digest([[r, digest(values[r["record_id"]])] for r in _ordered(rows)])


def _groups(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["physical_id"]].append(row)
    return dict(sorted(groups.items()))


def _check_support(task, groups, metric, *, training):
    if task["kind"] != "classification":
        return
    labels = set(task["labels"])
    support = Counter()
    for name, rows in groups.items():
        if any(type(row["label"]) is not str for row in rows):
            raise ValueError("INVALID_CLASS_LABEL")
        observed = {row["label"] for row in rows}
        if not observed <= labels:
            raise ValueError(f"UNDECLARED_LABEL: {name}")
        if metric == "worst_recall_specificity" and observed != labels:
            raise ValueError(f"BINARY_FOLD_MISSING_CLASS: {name} 设备缺少 " + ", ".join(sorted(labels-observed)))
        support.update(observed)
    missing = [k for k in task["labels"] if support[k] < (2 if training else 1)]
    if missing:
        raise ValueError("INSUFFICIENT_CLASS_SUPPORT: " + ", ".join(missing))


def preflight(cards, rows, values, *, parent=None, graph=None):
    """Verify the whole submitted source population before starting any fold."""
    return _preflight(cards, rows, values, parent=parent, graph=graph, choose=_shortlist)


def _preflight(cards, rows, values, *, parent, graph, choose):
    validate_cards(cards)
    capability_check(cards)
    from .learning import verify_training_batch

    verify_training_batch(cards, rows, values, parent=parent)
    groups = _groups(rows)
    if cards["strategy"]["mode"] == "initial":
        if len(groups) < 2:
            raise ValueError("NEED_TWO_DEVICES: 初始选型至少需要两台独立设备")
        _check_support(cards["task"]["task"], groups, cards["task"]["objective"]["metric"],
                       training=True)
    proposal = _plan(cards, records=len(rows), devices=len(groups), parent=parent,
                     graph=graph, choose=choose)
    # The identity of the data-bearing plan includes the submitted batch.
    proposal.pop("plan_sha256")
    proposal["train_sha256"] = _evidence(rows, values)
    return {**proposal, "plan_sha256": digest(proposal)}


def _score(task, metric, truth, predictions):
    if len(truth) != len(predictions) or not truth:
        raise ValueError("PREDICTION_COUNT")
    if metric == "mae":
        score = fsum(abs(y - p) for y, p in zip(truth, predictions, strict=True)) / len(truth)
        if not isfinite(score):
            raise ValueError("NONFINITE_MAE")
        return dict(score=score, unit=task["unit"])
    counts = Counter(zip(truth, predictions, strict=True))
    actual, predicted = Counter(truth), Counter(predictions)
    if metric == "worst_recall_specificity":
        neg = task.get("healthy_label", task["labels"][0])
        pos = next(k for k in task["labels"] if k != neg)
        recall = counts[pos, pos] / actual[pos]
        specificity = counts[neg, neg] / actual[neg]
        return dict(score=min(recall, specificity), balanced_accuracy=(recall + specificity) / 2,
                    positive_label=pos, recall=recall, specificity=specificity,
                    tp=counts[pos, pos], tn=counts[neg, neg], fp=counts[neg, pos], fn=counts[pos, neg])
    # Match the V6 observed/predicted union within each device.
    f1 = {k: 2 * counts[k, k] / (actual[k] + predicted[k]) for k in task["labels"]
          if actual[k] + predicted[k]}
    return dict(score=fsum(f1.values()) / len(f1), class_f1=f1)


def _summary(metric, folds):
    worst = max if metric == "mae" else min
    macro = fsum(f.get("balanced_accuracy", f["score"]) for f in folds) / len(folds)
    return dict(worst_score=worst(f["score"] for f in folds), macro_score=macro, folds=folds)


def _fold(cards, device, held, values, artifact):
    from .learning import predict

    predictions = predict(cards, artifact, [values[r["record_id"]] for r in held])
    result = _score(cards["task"]["task"], cards["task"]["objective"]["metric"],
                    [r["label"] for r in held], predictions)
    return dict(physical_id=device, held_count=len(held), held_sha256=_evidence(held, values),
                predictions_sha256=digest(predictions), **result)


def _ranking(item, spec, sign):
    return (sign * item["worst_score"], sign * item["macro_score"], spec["parameters"],
            spec["macs"], spec["primitive_count"], spec["graph_sha256"])


def design(cards, rows, values, *, parent=None, graph=None):
    """Return (numerical artifact, report). No holdout path is accepted."""
    proposal = preflight(cards, rows, values, parent=parent, graph=graph)
    return _fit_plan(cards, rows, values, proposal, parent)


def _fit_plan(cards, rows, values, proposal, parent):
    """Run the in-memory preflight result. No deserialized plan is accepted by public APIs."""
    from .learning import fit

    ordered = _ordered(rows)
    groups = _groups(ordered)
    metric = cards["task"]["objective"]["metric"]
    transfer = cards["strategy"]["mode"] == "transfer"
    results, calls = [], 0
    candidates = proposal["candidates"]
    if transfer:
        selected = candidates[0]
    else:
        for spec in candidates:
            folds = []
            for device, held in groups.items():
                train = [r for r in ordered if r["physical_id"] != device]
                features = {r["record_id"]: values[r["record_id"]] for r in train}
                model, audit = fit(cards, spec, train, features)
                calls += 1
                if device in audit["train_devices"] or audit["scaler_source"] != "TRAIN":
                    raise ValueError("FOLD_LEAKAGE")
                folds.append({**_fold(cards, device, held, values, model),
                              "training_devices": audit["train_devices"],
                              "training_sha256": audit["train_sha256"],
                              "scaler_sha256": digest(audit["scaler"])})
            results.append(dict(graph_sha256=spec["graph_sha256"], parameters=spec["parameters"],
                                macs=spec["macs"], **_summary(metric, folds)))
        sign = 1 if metric == "mae" else -1
        winner = min(range(len(candidates)), key=lambda i: _ranking(results[i], candidates[i], sign))
        selected = candidates[winner]
    model, audit = fit(cards, selected, ordered, values, parent=parent)
    calls += 1
    if (proposal["planned_fit_calls"] != calls or model["spec_sha256"] != selected["spec_sha256"]
            or model["train_sha256"] != proposal["train_sha256"]
            or proposal["train_sha256"] != _evidence(rows, values)
            or proposal["cards_sha256"] != digest(cards)):
        raise ValueError("COMPOSITION_PLAN_CHANGED_DURING_FIT")
    summary = dict(schema="phm.autogen.composition-study.v1", scope="TRAIN_ONLY",
                   selection="INHERITED_GRAPH" if transfer else "LEAVE_ONE_DEVICE_OUT",
                   metric=metric, direction="minimize" if metric == "mae" else "maximize",
                   macro_metric="balanced_accuracy" if metric == "worst_recall_specificity" else metric,
                   candidates=results, selected_graph_sha256=selected["graph_sha256"],
                   plan_sha256=proposal["plan_sha256"], selected_spec_sha256=selected["spec_sha256"],
                   artifact_sha256=model["artifact_sha256"], refit=audit, actual_fit_calls=calls,
                   independent_validation=False, production_approved=False)
    return model, {**summary, "study_sha256": digest(summary), "plan": proposal}


def evaluate(cards, artifact, rows, values, *, parent=None):
    """Score a fixed snapshot on independent devices, optionally paired to its parent.

    No ranking, fitting, calibration, threshold changes, or publication is performed.
    """
    from .learning import verify_artifact, verify_disjoint, verify_parent

    validate_cards(cards)
    capability_check(cards)
    verify_artifact(cards, artifact)
    if not rows or any(type(r) is not dict or r.get("role") != "VALIDATION" or "label" not in r
                       for r in rows):
        raise ValueError("VALIDATION_ONLY")
    verify_disjoint(artifact, rows, values)
    if parent is not None:
        verify_parent(cards, parent)
        if (artifact["strategy"].get("parent_sha256") != parent["artifact_sha256"]
                or artifact["graph"] != parent["graph"]):
            raise ValueError("INCUMBENT_MISMATCH")
        verify_disjoint(parent, rows, values)
    task = cards["task"]["task"]
    metric = cards["task"]["objective"]["metric"]
    if metric == "mae" and not all(type(r["label"]) in (int, float)
                                   and -1e12 <= r["label"] <= 1e12 for r in rows):
        raise ValueError("INVALID_REGRESSION_LABEL")
    groups = _groups(_ordered(rows))
    _check_support(task, groups, metric, training=False)

    def measure(snapshot):
        folds = [_fold(cards, device, held, values, snapshot) for device, held in groups.items()]
        return dict(artifact_sha256=snapshot["artifact_sha256"], **_summary(metric, folds))
    report = dict(schema="phm.autogen.composition-evaluation.v1", scope="VALIDATION_ONLY",
                  validation_sha256=_evidence(rows, values), held_devices=len(groups),
                  held_records=len(rows), metric=metric, candidate=measure(artifact),
                  parent=measure(parent) if parent is not None else None,
                  used_for_selection=False, production_approved=False)
    return {**report, "evaluation_sha256": digest(report)}
