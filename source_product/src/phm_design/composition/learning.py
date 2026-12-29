"""Device-isolated CPU learning and portable numeric snapshots for composed DAGs.

Only the approved primitives in the cards can be constructed. A digest detects
accidental changes, but is not a signature or proof of an asset's identity.
"""
from __future__ import annotations

from copy import deepcopy
from math import isfinite
from threading import RLock
from time import perf_counter

import torch
from torch.nn import functional as F

from ..industrial.telemetry import MAX_VALUES, MAX_WINDOWS, require
from ..industrial_contracts.contracts import HASH, IDENT
from ..io import digest
from .compiler import analyze, build, estimate_bytes
from .protocol import validate_cards, validate_document
from .search import capability_check


_SCHEMA = "phm.autogen.composed-model.v1"
_FIELDS = {"schema", "interface_sha256", "graph", "spec_sha256", "strategy", "devices",
           "input_shape", "record_hashes", "wave_hashes", "train_sha256", "scaler", "weights",
           "weights_sha256", "artifact_sha256"}
_SCALE_FLOOR = 1e-6
_CPU_RNG = RLock()


def _interface(cards):
    return digest({key: cards[key] for key in ("data", "task", "components")})


def _executable(cards):
    validate_cards(cards)
    capability_check(cards)


def _number(value):
    return type(value) in (float, int) and -1e12 <= value <= 1e12


def _shape(cards):
    inputs = cards["data"]["input"]
    return (["B", inputs["window_samples"]] if inputs["layout"] == "sequence" else ["B"]) + [
        len(inputs["channels"])]


def _check_windows(shape, windows):
    series = len(shape) == 3
    width, steps = shape[-1], shape[1] if series else 1
    require(type(windows) is list and 0 < len(windows) <= MAX_WINDOWS
            and len(windows) * steps * width <= MAX_VALUES, "COMPOSITION_BATCH_SIZE")

    def vector(x):
        return type(x) is list and len(x) == width and all(map(_number, x))

    for x in windows:
        valid = (type(x) is list and len(x) == steps and all(map(vector, x))) if series else vector(x)
        require(valid, "COMPOSITION_INPUT_SHAPE_OR_VALUE")


def _lineage(shape, rows, values, parent):
    require(type(rows) is list and 0 < len(rows) <= MAX_WINDOWS
            and all(type(r) is dict for r in rows), "COMPOSITION_BATCH_SIZE")
    ids = [r.get("record_id") for r in rows]
    devices = [r.get("physical_id") for r in rows]
    require(all(type(k) is str and IDENT.fullmatch(k) for k in ids + devices)
            and len(set(ids)) == len(ids) and type(values) is dict and set(values) == set(ids),
            "COMPOSITION_TRAIN_BINDING")
    x = [values[k] for k in ids]
    _check_windows(shape, x)
    # Ignore clock shifts, numeric spelling and signs on zero for waveform identity.
    # Independent tabular observations and flat sensor traces may naturally repeat.
    owners = {}
    if len(shape) == 3:
        for device, window in zip(devices, x, strict=True):
            if any(t != window[0] for t in window):
                key = digest([[float(v) or 0.0 for v in t] for t in window])
                require(owners.setdefault(key, device) == device, "COMPOSITION_DUPLICATE_WAVE")
    lineage = {"devices": set(devices), "record_hashes": {digest(k) for k in ids},
               "wave_hashes": set(owners)}
    if parent is not None:
        for name, seen in lineage.items():
            require(seen.isdisjoint(parent[name]), "COMPOSITION_REUSE_" + name.upper())
            seen.update(parent[name])
    return x, {k: sorted(v) for k, v in lineage.items()}


def verify_disjoint(parent, rows, values):
    """Check a fresh batch against an already verified artifact without reading labels."""
    _lineage(parent["input_shape"], rows, values, parent)


def _batch(cards, rows, values, parent):
    require(type(rows) is list and 0 < len(rows) <= MAX_WINDOWS
            and all(type(r) is dict and r.get("role") == "TRAIN" for r in rows),
            "COMPOSITION_TRAIN_ONLY")
    x, history = _lineage(_shape(cards), rows, values, parent)
    task = cards["task"]["task"]
    labels = [r.get("label") for r in rows]
    if task["kind"] == "classification":
        require(all(type(y) is str for y in labels) and set(labels) == set(task["labels"]),
                "COMPOSITION_TRAIN_CLASS_COVERAGE")
    else:
        require(all(map(_number, labels)), "COMPOSITION_REGRESSION_TARGET")
    return x, labels, history


def _scaler(x, target):
    # Preserve variation of high-offset measurements until after normalization.
    scale, center = torch.std_mean(x, dim=tuple(range(x.ndim - 1)), correction=0)
    out = {"center": center.tolist(), "scale": scale.clamp_min(_SCALE_FLOOR).tolist()}
    if target is not None:
        std, mean = torch.std_mean(target, correction=0)
        out.update(target_center=mean.item(), target_scale=std.clamp_min(_SCALE_FLOOR).item())
    return out


def _check_scaler(cards, scaler):
    width = len(cards["data"]["input"]["channels"])
    regression = cards["task"]["task"]["kind"] == "regression"
    fields = {"center", "scale"} | ({"target_center", "target_scale"} if regression else set())
    require(type(scaler) is dict and set(scaler) == fields, "COMPOSITION_SCALER_FIELDS")
    for field in fields:
        vals = [scaler[field]] if field.startswith("target_") else scaler[field]
        size = 1 if field.startswith("target_") else width
        lower = _SCALE_FLOOR if field.endswith("scale") else -1e12
        upper = 2e12 if field.endswith("scale") else 1e12
        require(type(vals) is list and len(vals) == size
                and all(type(v) is float and lower <= v <= upper for v in vals),
                "COMPOSITION_SCALER_" + field.upper())


def _normalize(x, scaler):
    return ((x - x.new_tensor(scaler["center"])) / x.new_tensor(scaler["scale"])).float()


def _array(data, shape):
    # Shape comes from the validated compiler, not from the stored data.
    require(type(data) is list and len(data) == shape[0], "COMPOSITION_WEIGHT_SHAPE")
    if len(shape) == 1:
        require(all(type(n) is float and isfinite(n) for n in data), "COMPOSITION_WEIGHT_VALUE")
    else:
        for child in data:
            _array(child, shape[1:])


def _selection(spec, strategy):
    """Resolve component instances to their own trainable primitive namespaces."""
    trainable = strategy.get("trainable", "all")
    available = [n["id"] for n in spec["nodes"] if n["parameters"] > 0]
    if trainable == "all":
        return available
    if trainable == "head":
        return [spec["graph"]["output"]]
    for name in trainable:
        require(name in available, "COMPOSITION_UNKNOWN_OR_STATELESS_INSTANCE_" + name)
    return [name for name in available if name in trainable]


def _restore(cards, artifact):
    require(type(artifact) is dict and set(artifact) == _FIELDS and artifact["schema"] == _SCHEMA,
            "COMPOSITION_ARTIFACT_FIELDS")
    require(artifact["interface_sha256"] == _interface(cards), "COMPOSITION_INTERFACE_CHANGED")
    validate_document("strategy", artifact["strategy"])
    spec = analyze(cards, artifact["graph"])
    require(spec["spec_sha256"] == artifact["spec_sha256"], "COMPOSITION_SPEC_CHANGED")
    require(digest(artifact["input_shape"]) == digest(spec["input_shape"]),
            "COMPOSITION_ARTIFACT_SHAPE")
    _selection(spec, artifact["strategy"])
    _check_scaler(cards, artifact["scaler"])
    for field in ("devices", "record_hashes", "wave_hashes"):
        seq = artifact[field]
        pattern = IDENT if field == "devices" else HASH
        require(type(seq) is list and all(type(v) is str and pattern.fullmatch(v) for v in seq)
                and seq == sorted(set(seq)), "COMPOSITION_HISTORY_" + field.upper())
    count = len(artifact["record_hashes"])
    require(0 < len(artifact["devices"]) <= count and len(artifact["wave_hashes"]) <= count
            and type(artifact["train_sha256"]) is str and HASH.fullmatch(artifact["train_sha256"]),
            "COMPOSITION_HISTORY")
    model = build(cards, artifact["graph"])
    state = model.state_dict()
    weights = artifact["weights"]
    require(type(weights) is dict and weights.keys() == state.keys(), "COMPOSITION_WEIGHT_FIELDS")
    for key, tensor in state.items():
        _array(weights[key], tensor.shape)
        val = tensor.new_tensor(weights[key])
        require(torch.isfinite(val).all() and val.tolist() == weights[key],
                "COMPOSITION_WEIGHT_PRECISION")
        state[key] = val
    require(digest(weights) == artifact["weights_sha256"] and artifact["artifact_sha256"] ==
            digest({k: v for k, v in artifact.items() if k != "artifact_sha256"}),
            "COMPOSITION_ARTIFACT_DIGEST")
    model.load_state_dict(state, strict=True)
    return model.eval(), spec


def _parent(cards, parent):
    st = cards["strategy"]
    require(st["mode"] == "transfer" and type(parent) is dict
            and parent.get("artifact_sha256") == st["parent_sha256"], "COMPOSITION_PARENT_REQUIRED")
    model, spec = _restore(cards, parent)
    _selection(spec, st)
    return model, spec


def verify_artifact(cards, artifact):
    """Check the complete numerical state without fitting or retaining it."""
    _executable(cards)
    with _CPU_RNG, torch.random.fork_rng(devices=[]):
        _restore(cards, artifact)


def verify_parent(cards, parent):
    """Also require a transfer strategy explicitly pinned to this parent."""
    _executable(cards)
    with _CPU_RNG, torch.random.fork_rng(devices=[]):
        _parent(cards, parent)


def verify_training_batch(cards, rows, values, *, parent=None):
    """Check the exact TRAIN partition and sample history before trying any fit."""
    _executable(cards)
    if cards["strategy"]["mode"] == "transfer":
        verify_parent(cards, parent)
    else:
        require(parent is None, "COMPOSITION_UNEXPECTED_PARENT")
    _batch(cards, rows, values, parent)


def _logits(model, inputs, width):
    out = model(inputs)
    require(out.shape == (len(inputs), width) and out.dtype == torch.float32
            and torch.isfinite(out).all().item(), "COMPOSITION_NONFINITE_OR_INVALID_OUTPUT")
    return out


def _optimize(model, spec, strategy, inputs, labels, task, started):
    # A frozen attention block also needs dropout disabled. Leave the gradient
    # path through a frozen block intact when tuning an earlier component.
    selected = _selection(spec, strategy)
    owners = {op: n["id"] for n in spec["nodes"] for op in n["primitive_ids"]}
    model.eval()
    for op, operator in model.operators.items():
        operator.train(owners[op] in selected)
    frozen, params = [], []
    for name, p in model.named_parameters():
        if owners[name.split(".")[1]] not in selected:
            p.requires_grad_(False)
            frozen.append(name)
        else:
            params.append(p)
    require(params, "COMPOSITION_NO_TRAINABLE_PARAMETERS")
    optimizer = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[strategy["optimizer"]]
    opt = optimizer(params, lr=strategy["learning_rate"])
    regression = task["kind"] == "regression"
    width = 1 if regression else len(task["labels"])
    if not regression:
        balance = torch.bincount(labels, minlength=width).float().reciprocal()
    for _ in range(strategy["steps"]):
        opt.zero_grad(set_to_none=True)
        out = _logits(model, inputs, width)
        loss = (F.l1_loss(out[:, 0], labels) if regression else
                F.cross_entropy(out, labels, weight=balance))
        require(torch.isfinite(loss).item(), "COMPOSITION_NONFINITE_LOSS")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
        require(torch.isfinite(norm).item(), "COMPOSITION_NONFINITE_GRADIENT")
        opt.step()
        require(perf_counter() - started <= strategy["max_fit_seconds"],
                "COMPOSITION_FIT_SECONDS_EXCEEDED")
    model.eval()
    with torch.no_grad():
        _logits(model, inputs, width)
    return sorted(frozen), sum(p.numel() for p in params), selected


@torch.inference_mode(False)
@torch.enable_grad()
@torch.autocast("cpu", enabled=False)
def fit(cards, spec, rows, values, *, parent=None):
    """Fit one declared graph. Caller supplies exactly the fitting fold's rows."""
    _executable(cards)
    require(type(spec) is dict and "graph" in spec, "COMPOSITION_SPEC_REQUIRED")
    verified = analyze(cards, spec["graph"])
    require(verified.keys() <= spec.keys() and digest({k: spec[k] for k in verified}) == digest(verified),
            "COMPOSITION_SPEC_CHANGED")
    st = cards["strategy"]
    require(type(rows) is list and 0 < len(rows) <= MAX_WINDOWS, "COMPOSITION_BATCH_SIZE")
    estimate = estimate_bytes(verified, len(rows))
    require(estimate <= st["max_memory_mb"] * 1024**2, "COMPOSITION_FIT_MEMORY_ESTIMATE")
    task = cards["task"]["task"]
    with _CPU_RNG, torch.random.fork_rng(devices=[]):
        if st["mode"] == "transfer":
            model, previous = _parent(cards, parent)
            require(previous["spec_sha256"] == verified["spec_sha256"],
                    "COMPOSITION_TRANSFER_GRAPH_CHANGED")
            # The temporary model's initialization is discarded on restore.
            # Seed dropout independently of this allocation and its ambient dtype.
            torch.random.default_generator.manual_seed(st["seed"])
        else:
            require(parent is None, "COMPOSITION_UNEXPECTED_PARENT")
            require(torch.get_default_dtype() == torch.float32,
                    "COMPOSITION_DEFAULT_DTYPE: 首次训练需要 PyTorch 默认类型为 float32，以复现初始权重")
            torch.random.default_generator.manual_seed(st["seed"])
            model = build(cards, verified["graph"])
        x, y, history = _batch(cards, rows, values, parent)
        # Only order rows once their IDs, labels and feature bindings have passed.
        order = sorted(range(len(rows)), key=lambda i: rows[i]["record_id"])
        train_sha = digest([[rows[i], digest(x[i])] for i in order])
        x, y = [x[i] for i in order], [y[i] for i in order]
        started = perf_counter()
        raw = torch.tensor(x, dtype=torch.float64, device="cpu")
        target = (raw.new_tensor(y) if task["kind"] == "regression" else None)
        scaler = deepcopy(parent["scaler"]) if parent else _scaler(raw, target)
        _check_scaler(cards, scaler)
        if target is not None:
            labels = ((target - scaler["target_center"]) / scaler["target_scale"]).float()
        else:
            ids = {k: i for i, k in enumerate(task["labels"])}
            labels = torch.tensor([ids[k] for k in y], dtype=torch.long, device="cpu")
        frozen, trainable, selected = _optimize(
            model, verified, st, _normalize(raw, scaler), labels, task, started)
        weights = {k: v.tolist() for k, v in model.state_dict().items()}
    require(all(torch.isfinite(p).all().item() for p in model.state_dict().values()),
            "COMPOSITION_NONFINITE_WEIGHTS")
    if frozen:
        require(all(weights[k] == parent["weights"][k] for k in frozen),
                "COMPOSITION_FROZEN_WEIGHTS_CHANGED")
    artifact = {
        "schema": _SCHEMA, "interface_sha256": _interface(cards),
        "graph": deepcopy(verified["graph"]), "spec_sha256": verified["spec_sha256"],
        "strategy": deepcopy(st), "input_shape": _shape(cards), **history, "train_sha256": train_sha,
        "scaler": scaler, "weights": weights, "weights_sha256": digest(weights),
    }
    artifact["artifact_sha256"] = digest(artifact)
    audit = {
        "trainable_parameters": trainable, "trainable_nodes": selected,
        "trainable_names": sorted(set(weights).difference(frozen)), "frozen_names": frozen,
        "weights_sha256": artifact["weights_sha256"], "train_records": len(rows),
        "train_sha256": train_sha, "train_devices": sorted({r["physical_id"] for r in rows}),
        "scaler_source": "PARENT" if parent else "TRAIN", "scaler": deepcopy(scaler),
        "loss": "mae" if target is not None else "balanced_cross_entropy",
        "parent_sha256": st.get("parent_sha256"), "estimated_bytes": estimate,
    }
    return artifact, audit


@torch.inference_mode()
@torch.autocast("cpu", enabled=False)
def predict(cards, artifact, windows):
    """Return labels in the task vocabulary or regression estimates in target units."""
    _executable(cards)
    _check_windows(_shape(cards), windows)
    with _CPU_RNG, torch.random.fork_rng(devices=[]):
        model, spec = _restore(cards, artifact)
    limit = cards["strategy"]["max_memory_mb"] * 1024**2
    chunk = limit // estimate_bytes(spec, 1)
    require(chunk > 0, "COMPOSITION_PREDICT_MEMORY_ESTIMATE")
    task, scaler = cards["task"]["task"], artifact["scaler"]
    predictions = []
    for i in range(0, len(windows), chunk):
        raw = torch.tensor(windows[i:i + chunk], dtype=torch.float64, device="cpu")
        out = _logits(model, _normalize(raw, scaler), spec["output_shape"][-1])
        if task["kind"] == "classification":
            predictions.extend(task["labels"][index] for index in out.argmax(dim=1).tolist())
        else:
            vals = out[:, 0].double() * scaler["target_scale"] + scaler["target_center"]
            require(torch.isfinite(vals).all().item(), "COMPOSITION_NONFINITE_REGRESSION")
            predictions.extend(vals.tolist())
    return predictions
