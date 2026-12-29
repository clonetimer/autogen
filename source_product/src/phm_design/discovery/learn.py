"""Bounded CPU regressors for self-supervision on already separated training pairs.

No holdout argument, channel selection or task ranking is available here. The
caller constructs legal contexts before fitting and selects models afterwards.
All models see exactly the same rows. No executable code is stored in snapshots.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from math import isfinite
from time import perf_counter

import numpy as np

from ..composition.protocol import validate_document
from ..io import digest


_SCHEMA = "phm.autogen.context-regressor.v1"
_ALPHA = 1.0
_LR = 0.03
_MIN_SCALE = 1e-12
_ROWS, _INPUTS, _OUTPUTS = 100_000, 256, 64
_VALUES = 4_000_000
_MAX_FORWARD_MACS = 4_000_000_000
_TIMEOUT = 60.0


def _check(condition, name):
    if not condition:
        raise ValueError("DISCOVERY_" + name)


def _matrix(value, width):
    arr = np.asarray(value)
    _check(arr.ndim == 2 and 1 <= arr.shape[0] <= _ROWS and 1 <= arr.shape[1] <= width
           and arr.size <= _VALUES, "MATRIX_SIZE")
    _check(arr.dtype.kind in "iuf", "MATRIX_TYPE")
    arr = np.asarray(arr, dtype="<f8", order="C")
    _check(np.isfinite(arr).all() and np.abs(arr).max() <= 1e12, "MATRIX_RANGE")
    return arr


def _fingerprint(x, y):
    return digest([{"shape": list(a.shape), "sha256": sha256(a).hexdigest()} for a in (x, y)])


def _standardize(a, center, scale):
    # Zero is an explicit constant-feature marker. New values on a channel that
    # was flat on TRAIN carry no learned effect, even for a randomly initialized MLP.
    return np.divide(a-center, scale, out=np.zeros_like(a), where=scale != 0)


def _fit_scaler(a):
    # Compute in FP64 before conversion to model precision. Explicitly preserve
    # repeated values whose sum divided by n need not equal the original value.
    flat = np.ptp(a, axis=0) == 0
    center = np.where(flat, a[0], a.mean(axis=0))
    scale = np.where(flat, 0., np.maximum(a.std(axis=0), _MIN_SCALE))
    return _standardize(a, center, scale), {"center": center.tolist(), "scale": scale.tolist()}


def _recipe(components):
    """Resolve the mathematical recipes, independent of their catalog aliases."""
    validate_document("components", components)
    dense = head = None
    for item in components["items"]:
        ops = [op["op"] for op in item["nodes"]]
        if dense is None and item["role"] == "feature" and ops == ["linear", "silu"]:
            dense = item
        if head is None and item["role"] == "head" and ops == ["linear"]:
            head = item
    _check(dense is not None and head is not None, "NEED_DENSE_AND_HEAD")
    return dense, head


def _snapshot(meta, kind, seed, width, weights):
    f, k = meta["inputs"], meta["outputs"]
    macs = f*k if kind == "ridge" else (f+k)*width
    # The ridge intercept is implicit in centering; the comparable raw affine map
    # has f*k slopes and k offsets. Fixed preprocessing is excluded in both counts.
    snap = dict(**deepcopy(meta), kind=kind, seed=seed, hidden=width, weights=weights,
                id="ridge" if kind == "ridge" else f"mlp_{seed}",
                parameters=macs+width+k, macs_per_context=macs)
    snap["artifact_sha256"] = digest(snap)
    return snap


def _train_mlp(torch, dense, x, y, seed, steps, start):
    from ..composition.compiler import _operator

    torch.random.default_generator.manual_seed(seed)
    project, activation = dense["nodes"]
    width = project["args"]["width"]
    head = {"op": "linear", "args": {"width": y.shape[1]}}
    net = torch.nn.Sequential(_operator(project, x.shape[1]), _operator(activation, width),
                              _operator(head, width))
    opt = torch.optim.Adam(net.parameters(), lr=_LR)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(net(x), y)
        _check(torch.isfinite(loss).item(), "NONFINITE_LOSS")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
        _check(torch.isfinite(norm).item(), "NONFINITE_GRADIENT")
        opt.step()
        _check(perf_counter()-start <= _TIMEOUT, "FIT_TIMEOUT")
    _check(all(torch.isfinite(v).all().item() for v in net.parameters()), "NONFINITE_WEIGHTS")
    return {name: tensor.tolist() for name, tensor in net.state_dict().items()}


def _training_pairs(x, y):
    x, y = _matrix(x, _INPUTS), _matrix(y, _OUTPUTS)
    n, f = x.shape
    _check(len(y) == n and n >= 2, "TRAIN_ROWS")
    _check(n * f * (f+y.shape[1]) <= _MAX_FORWARD_MACS, "FIT_BUDGET")
    return x, y


def _ridge_and_contexts(x, y, components):
    n, f = x.shape
    train_sha = _fingerprint(x, y)
    x, sx = _fit_scaler(x)
    y, sy = _fit_scaler(y)
    meta = dict(schema=_SCHEMA, inputs=f, outputs=y.shape[1], train_rows=n, train_sha256=train_sha,
                components_sha256=digest(components), x_scaler=sx, y_scaler=sy)
    w = np.linalg.solve(x.T @ x + _ALPHA*np.eye(f), x.T @ y)
    _check(np.isfinite(w).all(), "NONFINITE_WEIGHTS")
    ridge = _snapshot(dict(**meta, alpha=_ALPHA), "ridge", None, 0, {"coef": w.tolist()})
    return ridge, meta, x, y


def fit_ridge(x, y, components):
    """Fit a single NumPy ridge model for control contexts, with no neural training."""
    x, y = _training_pairs(x, y)
    validate_document("components", components)
    return _ridge_and_contexts(x, y, components)[0]


def fit_models(x, y, components, *, seeds=(11, 29, 47), steps=48):
    """Fit ridge plus one MLP per seed on [N,F] contexts and [N,K] targets.

    N >= 2. Ridge minimizes ||XW-Y||² + ||W||² in standardized coordinates.
    Neural candidates use full-batch FP32 mean squared error and the V7
    linear-SiLU feature recipe followed by a linear output of width K.
    """
    x, y = _training_pairs(x, y)
    n, f = x.shape
    k = y.shape[1]
    _check(type(seeds) in (tuple, list) and 1 <= len(seeds) <= 8
           and all(type(s) is int and 0 <= s < 2**32 for s in seeds)
           and len(set(seeds)) == len(seeds), "SEEDS")
    _check(type(steps) is int and 1 <= steps <= 256, "STEPS")
    dense, head = _recipe(components)
    width = dense["nodes"][0]["args"]["width"]
    _check(n * width <= _VALUES and n * (f+k) * width * steps * len(seeds) <= _MAX_FORWARD_MACS,
           "FIT_BUDGET")
    start = perf_counter()
    ridge, meta, x, y = _ridge_and_contexts(x, y, components)
    models = [ridge]
    neural = dict(**meta, feature=dense["id"], head=head["id"], steps=steps,
                  optimizer="adam", learning_rate=_LR, loss="mse_z")
    from ..semantics.reconstruct import _cpu

    with _cpu() as torch, torch.enable_grad():
        tx, ty = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        for seed in seeds:
            weights = _train_mlp(torch, dense, tx, ty, seed, steps, start)
            models.append(_snapshot(neural, "mlp", seed, width, weights))
    return models


def _stored(values, shape):
    _check(type(values) is list and len(values) == shape[0], "SNAPSHOT_SHAPE")
    if len(shape) == 2:
        _check(all(type(row) is list and len(row) == shape[1] for row in values), "SNAPSHOT_SHAPE")
        entries = (v for row in values for v in row)
    else:
        entries = iter(values)
    _check(all(type(v) is float and isfinite(v) and abs(v) <= 2e12 for v in entries),
           "SNAPSHOT_NUMBER")
    return np.array(values, dtype=np.float64)


def _scaler(scaler, size):
    _check(type(scaler) is dict and set(scaler) == {"center", "scale"}, "SNAPSHOT_SCALER")
    center, scale = (_stored(scaler[name], (size,)) for name in ("center", "scale"))
    _check(np.all((scale == 0) | (scale >= _MIN_SCALE)), "SNAPSHOT_SCALE")
    return center, scale


def _neural_predict(x, weights, width, outputs):
    from ..semantics.reconstruct import _cpu

    shapes = {"0.weight": (width, x.shape[1]), "0.bias": (width,),
              "2.weight": (outputs, width), "2.bias": (outputs,)}
    _check(set(weights) == set(shapes), "SNAPSHOT_WEIGHTS")
    with _cpu() as torch, torch.no_grad():
        params = {}
        for key, shape in shapes.items():
            array = _stored(weights[key], shape)
            _check(np.array_equal(array.astype(np.float32), array), "SNAPSHOT_PRECISION")
            params[key] = torch.tensor(array, dtype=torch.float32)
        a = torch.tensor(x, dtype=torch.float32)
        hidden = torch.nn.functional.linear(a, params["0.weight"], params["0.bias"])
        out = torch.nn.functional.linear(torch.nn.functional.silu(hidden),
                                         params["2.weight"], params["2.bias"])
        return out.double().numpy()


def predict(model, x):
    """Replay an FP64 ridge or FP32 MLP from JSON, returning raw-unit [N,K] FP64."""
    _check(type(model) is dict and model.get("schema") == _SCHEMA
           and model.get("artifact_sha256") == digest({k: v for k, v in model.items()
                                                       if k != "artifact_sha256"}), "SNAPSHOT_DIGEST")
    x = _matrix(x, _INPUTS)
    f, k, width = (model.get(q) for q in ("inputs", "outputs", "hidden"))
    _check(type(f) is int and f == x.shape[1] and type(k) is int and 1 <= k <= _OUTPUTS
           and type(width) is int and len(x)*max(width, k) <= _VALUES, "PREDICT_SHAPE")
    x = _standardize(x, *_scaler(model.get("x_scaler"), f))
    center, scale = _scaler(model.get("y_scaler"), k)
    weights = model.get("weights")
    _check(type(weights) is dict, "SNAPSHOT_WEIGHTS")
    if model.get("kind") == "ridge":
        _check(width == 0 and set(weights) == {"coef"}, "SNAPSHOT_WEIGHTS")
        z = x @ _stored(weights["coef"], (f, k))
    else:
        _check(model.get("kind") == "mlp" and 1 <= width <= 128, "SNAPSHOT_KIND")
        z = _neural_predict(x, weights, width, k)
    out = z*scale + center
    _check(np.isfinite(out).all(), "NONFINITE_PREDICTION")
    return out
