"""TRAIN-only design for numeric feature tables from a validated design input."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum, isfinite
from time import perf_counter

from ..industrial.telemetry import MAX_VALUES, MAX_WINDOWS, RESERVED, require
from ..industrial_contracts import ContractRejected
from ..industrial_contracts.contracts import IDENT, _fingerprint
from ..industrial_contracts.design_engine import MAX_SOURCE_FITS


def _number(value):
    return type(value) in (int, float) and -1e12 <= value <= 1e12


def _matrix(rows, width):
    require(type(rows) is list and 0 < len(rows) <= MAX_WINDOWS
            and len(rows) * width <= MAX_VALUES, "TABLE_DATA_BUDGET")
    require(all(type(row) is list and len(row) == width and all(map(_number, row))
                for row in rows), "TABLE_EXPECTED_FINITE_NUMERIC_ROWS")


def _check_train(contract, records, values):
    task, data = contract["task"], contract["input"]
    require(data["layout"] == "tabular", "TABLE_LAYOUT_REQUIRED")
    require(contract["data"]["split"] == "physical_group", "TABLE_PHYSICAL_GROUP_REQUIRED")
    require(contract["lifecycle"]["mode"] == "initial", "TABLE_UPDATE_UNSUPPORTED")
    metrics = {"classification": "macro_f1", "regression": "mae"}
    require(task["kind"] in metrics and contract["objective"]["metric"] == metrics[task["kind"]],
            "TABLE_UNSUPPORTED_TASK_OR_METRIC")
    channels = [item["name"] for item in data["channels"]]
    names = {name.lower() for name in channels}
    require(channels and len(names) == len(channels)
            and names.isdisjoint(RESERVED | {"start_utc", "end_utc", "event_observed",
                                             task["target"].lower()})
            and all(c["available_at_decision"] is True for c in data["channels"]),
            "TABLE_PROTECTED_OR_UNAVAILABLE_CHANNEL")
    require(type(records) is list and 0 < len(records) <= MAX_WINDOWS
            and all(type(r) is dict and r.get("role") == "TRAIN" for r in records),
            "TABLE_TRAIN_ONLY")
    ids = [r.get("record_id") for r in records]
    groups = [r.get("physical_id") for r in records]
    require(all(type(key) is str and IDENT.fullmatch(key) for key in ids + groups)
            and len(set(ids)) == len(ids) and type(values) is dict and set(ids) == set(values),
            "TABLE_RECORD_BINDING")
    _matrix([values[key] for key in ids], len(channels))
    devices = sorted(set(groups))
    require(len(devices) >= 2, "TABLE_NEED_TWO_PHYSICAL_DEVICES")
    if task["kind"] == "classification":
        classes = task["labels"]
        support = defaultdict(set)
        for row in records:
            require(type(row.get("label")) is str, "TABLE_LABEL")
            support[row["label"]].add(row["physical_id"])
        # A held-out device can lack classes, but every fitting fold needs all.
        require(len(classes) >= 2 and len(set(classes)) == len(classes)
                and set(classes) == set(support) and all(len(s) >= 2 for s in support.values()),
                "TABLE_NEED_TWO_DEVICES_PER_DECLARED_CLASS")
    else:
        require(all(_number(row.get("label")) for row in records), "TABLE_NUMERIC_TARGET")
    return channels, devices


def table_plan(contract, records, values):
    """Size candidates without importing sklearn.

    The bound counts prediction scalars (including center and scale), not
    estimator metadata, solver workspace or serialized storage bytes.
    """
    channels, devices = _check_train(contract, records, values)
    task, budget = contract["task"], contract["budget"]
    limit = min(budget["max_trials"], (MAX_SOURCE_FITS - 1) // len(devices))
    require(limit > 0, "TABLE_NO_REFIT_BUDGET")
    n, c = len(records), len(channels)
    classification = task["kind"] == "classification"
    k = len(task["labels"]) if classification else 1
    # RidgeClassifier stores a single decision function for binary labels.
    linear_size = (c + 1) * (k if k > 2 else 1)
    ridge = "RidgeClassifier" if classification else "Ridge"
    tree = "DecisionTreeClassifier" if classification else "DecisionTreeRegressor"
    ridge_options = {"alpha": 1.0, "solver": "lsqr", "max_iter": 256, "tol": 1e-6}
    depth = 3
    # Worst case: feature and threshold per internal node and k scores per node.
    tree_size = 2 * (2**depth - 1) + k * (2**(depth + 1) - 1)
    options = [
        ("linear", "identity", ridge, ridge_options, linear_size),
        ("linear", "standardize", ridge, ridge_options, linear_size + 2 * c),
        ("tree", "identity", tree, {"max_depth": depth, "random_state": budget["seed"]},
         tree_size),
    ]
    specs = []
    for family, transform, head, params, bound in options:
        if bound > budget.get("max_parameters", float("inf")):
            continue
        # FP64 equivalents for the matrix, slices, preprocessing, labels,
        # solver workspace and parameters. This is not a process RSS limit.
        copies = 8 if transform == "standardize" else 6
        estimate = 8 * (n * (copies * c + 4 * k + 16) + 4 * bound)
        if estimate > budget["max_memory_mb"] * 1024**2:
            continue
        specs.append({
            "id": f"{transform}_{head}", "family": family, "transform": transform,
            "head": head, "hyperparameters": dict(params), "channels": list(channels),
            "input_shape": [c], "output_shape": [1], "labels": list(task.get("labels", [])),
            "parameter_bound": bound, "estimated_tensor_bytes": estimate,
        })
        if len(specs) >= limit:
            break
    require(specs, "TABLE_NO_CANDIDATE_WITHIN_PARAMETER_OR_MEMORY_BUDGET")
    return specs


class _Predictor:
    def __init__(self, model, spec):
        self.model = model
        self.width = len(spec["channels"])
        self.labels = tuple(spec["labels"])

    def predict(self, rows):
        """Consume only rows of features in the exact declared channel order."""
        _matrix(rows, self.width)
        predictions = self.model.predict(rows).tolist()
        if self.labels:
            return [self.labels[i] for i in predictions]
        require(all(map(isfinite, predictions)), "TABLE_NONFINITE_PREDICTION")
        return predictions


def _fit(spec, rows, values, seconds):
    from sklearn.linear_model import Ridge, RidgeClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    heads = {cls.__name__: cls for cls in (
        Ridge, RidgeClassifier, DecisionTreeClassifier, DecisionTreeRegressor,
    )}
    scale = spec["transform"] == "standardize"
    model = Pipeline([("transform", StandardScaler() if scale else "passthrough"),
                      ("head", heads[spec["head"]](**spec["hyperparameters"]))])
    ids = [r["record_id"] for r in rows]
    x = [values[key] for key in ids]
    classes = {label: i for i, label in enumerate(spec["labels"])}
    y = [classes[r["label"]] if classes else r["label"] for r in rows]
    # Equal total influence per device, preserving mean row weight = 1.
    counts = Counter(r["physical_id"] for r in rows)
    weights = [len(rows) / (len(counts) * counts[r["physical_id"]]) for r in rows]
    kwargs = {"transform__sample_weight": weights} if scale else {}
    start = perf_counter()
    try:
        model.fit(x, y, head__sample_weight=weights, **kwargs)
    except (ValueError, ArithmeticError, MemoryError) as exc:
        raise ContractRejected("PHM_TABLE_FIT_FAILED_" + spec["id"]) from exc
    require(perf_counter() - start <= seconds, "TABLE_POSTHOC_FIT_SECONDS_EXCEEDED")
    audit = {
        "train_count": len(ids), "train_counts_by_device": dict(counts),
        "train_ids_sha256": _fingerprint(ids),
    }
    if scale:
        scaler = model.named_steps["transform"]
        audit.update(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist())
    return _Predictor(model, spec), audit


def _metrics(truth, predictions, labels):
    if not labels:
        error = fsum(abs(y - p) for y, p in zip(truth, predictions, strict=True))
        return {"absolute_error_sum": error, "score": error / len(truth)}
    actual, predicted = Counter(truth), Counter(predictions)
    correct = Counter(y for y, p in zip(truth, predictions, strict=True) if y == p)
    counts, scores = {}, []
    for label in labels:
        tp = correct[label]
        counts[label] = {"tp": tp, "fp": predicted[label] - tp, "fn": actual[label] - tp}
        # Match macro-F1 over the union of observed and predicted classes.
        denominator = actual[label] + predicted[label]
        if denominator:
            scores.append(2 * tp / denominator)
    return {"per_class": counts, "scored_classes": len(scores), "score": fsum(scores) / len(scores)}


def design_table(contract, records, values):
    """Fit fresh pipelines per physical fold. Refit the winner on TRAIN once."""
    specs = table_plan(contract, records, values)
    try:
        import sklearn
        from threadpoolctl import threadpool_limits
    except ImportError as exc:
        raise ContractRejected("PHM_TABLE_NEEDS_SCIKIT_LEARN") from exc
    devices = sorted({r["physical_id"] for r in records})
    records = sorted(records, key=lambda row: row["record_id"])
    metric = contract["objective"]["metric"]
    maximize = metric == "macro_f1"
    seconds = contract["budget"]["max_fit_seconds"]
    candidates = []
    calls = 0
    with threadpool_limits(limits=1):
        for spec in specs:
            folds = []
            for device in devices:
                train = [row for row in records if row["physical_id"] != device]
                held = [row for row in records if row["physical_id"] == device]
                fitted, audit = _fit(spec, train, values, seconds)
                calls += 1
                ids = [r["record_id"] for r in held]
                predictions = fitted.predict([values[rid] for rid in ids])
                scores = _metrics([r["label"] for r in held], predictions, spec["labels"])
                folds.append({"physical_id": device, "held_count": len(held),
                              "held_ids_sha256": _fingerprint(ids), **audit, **scores})
            scores = [fold["score"] for fold in folds]
            candidates.append({
                "spec": spec, "folds": folds,
                "worst_score": min(scores) if maximize else max(scores),
                "macro_score": fsum(scores) / len(devices),
            })
        sign = -1 if maximize else 1
        selected = min(candidates, key=lambda c: (
            sign * c["worst_score"], sign * c["macro_score"],
            c["spec"]["parameter_bound"], c["spec"]["id"],
        ))["spec"]
        winner, refit = _fit(selected, records, values, seconds)
        calls += 1
    study = {
        "schema": "phm.autogen.tabular-study.v1", "sklearn_version": sklearn.__version__,
        "selection_scope": "TRAIN", "selection_method": "TRAIN_LEAVE_ONE_DEVICE_OUT",
        "device_weighting": "equal_in_fit_and_score",
        "metric": metric, "direction": "maximize" if maximize else "minimize",
        "devices": devices, "candidates": candidates, "selected_spec": selected,
        "actual_fit_calls": calls, "hard_fit_limit": MAX_SOURCE_FITS, "refit": refit,
        "contract_sha256": _fingerprint(contract),
        "train_sha256": _fingerprint([[r, _fingerprint(values[r["record_id"]])] for r in records]),
        "independent_validation_required": True, "production_approved": False,
    }
    study["selection_sha256"] = _fingerprint(study)
    return winner, study
