"""Opt-in, offline reconstruction on complete *unlabeled* waveform windows.

The same causal V7 encoder is applied forward and to the time-reversed input.
The mask bit is an extra channel. Both branches see only visible observations.
A pointwise linear decoder is optimized solely at masked positions. Future
neighbors are required; this is not a forecasting or a streaming model.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from math import fsum
from time import perf_counter

from ..composition.protocol import validate_document
from ..industrial.telemetry import require
from ..io import digest


_SCHEMA = "phm.autogen.waveform-encoder.v1"
_MAX_TRAIN_MACS = 10_000_000_000


@contextmanager
def _cpu():
    import torch
    from ..composition.learning import _CPU_RNG

    with _CPU_RNG, torch.random.fork_rng(devices=[]), torch.device("cpu"), \
            torch.inference_mode(False), torch.autocast("cpu", enabled=False):
        require(torch.get_default_dtype() == torch.float32, "RECONSTRUCTION_FLOAT32_REQUIRED")
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            yield torch
        finally:
            torch.set_num_threads(previous)


def _recipe(data, components, strategy):
    for name, doc in (("data", data), ("components", components), ("strategy", strategy)):
        validate_document(name, doc)
    spec = data["input"]
    require(data["data"]["origin"] != "unknown" and data["data"]["split"] == "physical_group",
            "RECONSTRUCTION_SOURCE_OR_SPLIT")
    require(spec["layout"] == "sequence" and spec["window_samples"] >= 3
            and len({ch["sampling_hz"] for ch in spec["channels"]}) == 1,
            "RECONSTRUCTION_SYNCHRONOUS_SEQUENCE_REQUIRED")
    require(strategy["mode"] == "initial" and strategy["allow_parallel"]
            and strategy["max_nodes"] >= 6, "RECONSTRUCTION_TWO_PATH_BUDGET")
    for item in components["items"]:
        nodes = item["nodes"]
        if (item["role"] == "encoder" and len(nodes) == 2 and nodes[0]["op"] == "conv"
                and nodes[1]["op"] in {"silu", "relu", "tanh"}):
            args = nodes[0]["args"]
            if args["kernel"] >= 3 and args["dilation"] == 1:
                return item
    raise ValueError("RECONSTRUCTION_NEEDS_ADJACENT_CONV_ACTIVATION")


def _budget(recipe, shape, strategy, records):
    _, t, c = shape
    args = recipe["nodes"][0]["args"]
    w, k = args["width"], args["kernel"]
    params = w * ((c+1)*k+1) + c * (2*w+1)
    macs = t * (2*w*(c+1)*k + 2*w*c)
    memory = params*32 + records*t*(160*(c+1) + 112*w + 8*(c+1)*k)
    require(params <= strategy["max_parameters"] and macs <= strategy["max_macs"],
            "RECONSTRUCTION_MODEL_BUDGET")
    require(memory <= min(512, strategy["max_memory_mb"])*1024**2 and records*t*2*w <= 2_000_000,
            "RECONSTRUCTION_MEMORY_ESTIMATE")
    return dict(parameters=params, macs_per_window=macs, estimated_bytes=memory,
                mask_length=min(k-1, max(1, t//8)), representation=["B", t, 2*w])


def _model(torch, recipe, channels):
    from ..graph import CausalConvolution
    conv, active = recipe["nodes"]
    layer = {"silu": torch.nn.SiLU, "relu": torch.nn.ReLU, "tanh": torch.nn.Tanh}[active["op"]]
    return torch.nn.ModuleDict({
        "encoder": CausalConvolution(channels+1, conv["args"]),
        "activation": layer(),
        "decoder": torch.nn.Linear(2*conv["args"]["width"], channels),
    })


def _features(torch, model, x, mask):
    visible = torch.cat((x.masked_fill(mask[..., None], 0), mask[..., None].float()), dim=2)

    def branch(value):
        return model["activation"](model["encoder"](value))

    return torch.cat((branch(visible), branch(visible.flip(1)).flip(1)), dim=2)


def _fit(torch, recipe, strategy, train, length):
    from ..composition.learning import _normalize, _scaler

    start = perf_counter()
    torch.random.default_generator.manual_seed(strategy["seed"])
    scaler = _scaler(train, None)
    x = _normalize(train, scaler)
    n, t, c = x.shape
    model = _model(torch, recipe, c)
    optimizer = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[strategy["optimizer"]]
    opt = optimizer(model.parameters(), lr=strategy["learning_rate"])
    generator = torch.Generator().manual_seed(strategy["seed"])
    with torch.enable_grad():
        for _ in range(strategy["steps"]):
            left = torch.randint(1, t-length, (n, 1), generator=generator)
            rel = torch.arange(t) - left
            mask = (rel >= 0) & (rel < length)
            opt.zero_grad(set_to_none=True)
            pred = model["decoder"](_features(torch, model, x, mask))
            loss = (pred[mask] - x[mask]).square().mean()
            require(torch.isfinite(loss).item(), "RECONSTRUCTION_NONFINITE_LOSS")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            require(torch.isfinite(norm).item(), "RECONSTRUCTION_NONFINITE_GRADIENT")
            opt.step()
            require(perf_counter()-start <= strategy["max_fit_seconds"], "RECONSTRUCTION_TIMEOUT")
    require(all(torch.isfinite(p).all().item() for p in model.parameters()),
            "RECONSTRUCTION_NONFINITE_WEIGHTS")
    return model.eval(), scaler


def _score(torch, model, scaler, raw, ids, seed, length, channels):
    from ..composition.learning import _normalize

    n, t, _ = raw.shape
    # Independent of the values, their ordering on disk and fitted parameters.
    starts = [1 + int(digest([seed, rid]), 16) % (t-length-1) for rid in ids]
    i = torch.arange(n)
    left = torch.tensor(starts)
    offsets = torch.arange(length)
    positions = left[:, None] + offsets
    mask = torch.zeros((n, t), dtype=torch.bool).scatter_(1, positions, True)
    truth = raw[mask].reshape(n, length, -1)
    a, b = raw[i, left-1], raw[i, left+length]
    alpha = (offsets.double()+1) / (length+1)
    interp = a[:, None] + (b-a)[:, None]*alpha[None, :, None]
    center, scale = raw.new_tensor(scaler["center"]), raw.new_tensor(scaler["scale"])
    with torch.no_grad():
        z = _features(torch, model, _normalize(raw, scaler), mask)
        result = model["decoder"](z)[mask].double().reshape_as(truth)*scale + center
    errors = {k: (pred-truth).abs().mean((0, 1))
              for k, pred in (("model", result), ("interpolation", interp), ("mean", center))}
    require(all(torch.isfinite(err).all().item() for err in errors.values()),
            "RECONSTRUCTION_NONFINITE_SCORE")
    return dict(mask_sha256=digest([length, list(zip(ids, starts, strict=True))]),
                masked_steps=n*length, mae={k: (v/scale).mean().item() for k, v in errors.items()},
                by_channel=[dict(channel=ch["name"], unit=ch["unit"],
                                 mae={k: err[j].item() for k, err in errors.items()})
                            for j, ch in enumerate(channels)])


def reconstruct(data, components, strategy, rows, values):
    """Leave one physical device out per fold. Refit once on all UNLABELED rows."""
    from ..composition.learning import _lineage

    recipe = _recipe(data, components, strategy)
    require(type(rows) is list and rows and all(type(r) is dict and r.get("role") == "UNLABELED"
            and "label" not in r and "target" not in r for r in rows), "RECONSTRUCTION_UNLABELED_ONLY")
    channels = data["input"]["channels"]
    shape = ["B", data["input"]["window_samples"], len(channels)]
    _, history = _lineage(shape, rows, values, None)
    devices = history["devices"]
    require(2 <= len(devices) <= 16, "RECONSTRUCTION_NEED_2_TO_16_DEVICES")
    budget = _budget(recipe, shape, strategy, len(rows))
    work = budget["macs_per_window"]*len(rows)*(strategy["steps"]*len(devices)+1)
    require(work <= _MAX_TRAIN_MACS, "RECONSTRUCTION_TOTAL_FORWARD_BUDGET")
    records = sorted(rows, key=lambda r: r["record_id"])
    ids = [r["record_id"] for r in records]
    hashes = [digest([r, digest(values[r["record_id"]])]) for r in records]
    folds = []
    with _cpu() as torch:
        raw = torch.tensor([values[k] for k in ids], dtype=torch.float64)
        for device in devices:
            held = [i for i, r in enumerate(records) if r["physical_id"] == device]
            train = [i for i, r in enumerate(records) if r["physical_id"] != device]
            model, scaler = _fit(torch, recipe, strategy, raw[train], budget["mask_length"])
            score = _score(torch, model, scaler, raw[held], [ids[i] for i in held],
                           strategy["seed"], budget["mask_length"], channels)
            folds.append(dict(physical_id=device, held_records=len(held), train_records=len(train),
                              train_devices=[d for d in devices if d != device], scaler=scaler,
                              train_sha256=digest([hashes[i] for i in train]), **score))
        model, scaler = _fit(torch, recipe, strategy, raw, budget["mask_length"])
        weights = {k: v.tolist() for k, v in model.state_dict().items()}
    snapshot = dict(schema=_SCHEMA, data_sha256=digest(data), components_sha256=digest(components),
                    strategy=deepcopy(strategy), encoder=recipe["id"], scaler=scaler, weights=weights,
                    train_sha256=digest(hashes), **history)
    snapshot["artifact_sha256"] = digest(snapshot)
    settings = dict(**budget, encoder=recipe["id"], strategy=deepcopy(strategy),
                    forward_macs_total=work, loss="masked_mse_z", metric="masked_mae_z",
                    mask="one_interior_block_all_channels", mask_seed_rule="sha256([seed,record_id])",
                    input_shape=shape, architecture="shared_forward_reverse_conv_mask_bit_linear_decoder")
    report = dict(schema="phm.autogen.masked-reconstruction.v1", scope="UNLABELED_ONLY",
                  records=len(rows), devices=len(devices), settings=settings, folds=folds,
                  macro_mae={k: fsum(f["mae"][k] for f in folds)/len(folds) for k in folds[0]["mae"]},
                  artifact_sha256=snapshot["artifact_sha256"], labels_used=False, production_approved=False,
                  limitations=["双向编码需完整窗口，不能用于逐点在线预测。",
                               "误差以各折训练设备的通道标准差归一化，按通道及设备等权。标准差下限为 1e-6。",
                               "最终快照已用全部无标签设备重拟合。重建误差无法证明故障类别或健康状态。"])
    return {"snapshot": snapshot, "report": report}


def encode(data, components, snapshot, windows):
    """Replay the fitted representation [B, T, 2*encoder_width] without masking."""
    from ..composition.learning import _array, _check_windows, _normalize

    require(type(snapshot) is dict and snapshot.get("schema") == _SCHEMA
            and snapshot.get("artifact_sha256") == digest({k: v for k, v in snapshot.items()
                                                           if k != "artifact_sha256"}),
            "RECONSTRUCTION_SNAPSHOT_DIGEST")
    require(snapshot.get("data_sha256") == digest(data)
            and snapshot.get("components_sha256") == digest(components), "RECONSTRUCTION_INTERFACE")
    strategy = snapshot.get("strategy")
    recipe = _recipe(data, components, strategy)
    require(snapshot.get("encoder") == recipe["id"], "RECONSTRUCTION_ENCODER_CHANGED")
    c = len(data["input"]["channels"])
    shape = ["B", data["input"]["window_samples"], c]
    _check_windows(shape, windows)
    _budget(recipe, shape, strategy, len(windows))
    scaler = snapshot.get("scaler")
    require(type(scaler) is dict and set(scaler) == {"center", "scale"}, "RECONSTRUCTION_SCALER")
    for name, minimum in (("center", -1e12), ("scale", 1e-6)):
        _array(scaler[name], [c])
        require(all(minimum <= v <= 2e12 for v in scaler[name]), "RECONSTRUCTION_SCALER")
    with _cpu() as torch, torch.no_grad():
        model = _model(torch, recipe, c).eval()
        state, weights = model.state_dict(), snapshot.get("weights")
        require(type(weights) is dict and weights.keys() == state.keys(), "RECONSTRUCTION_WEIGHTS")
        for name, tensor in state.items():
            _array(weights[name], tensor.shape)
            state[name] = tensor.new_tensor(weights[name])
            require(state[name].tolist() == weights[name], "RECONSTRUCTION_WEIGHT_PRECISION")
        model.load_state_dict(state)
        raw = torch.tensor(windows, dtype=torch.float64)
        z = _features(torch, model, _normalize(raw, scaler), torch.zeros(raw.shape[:2], dtype=torch.bool))
        require(torch.isfinite(z).all().item(), "RECONSTRUCTION_NONFINITE_ENCODING")
        return z.tolist()
