"""Fixed candidate families and paired metrics for the P4 thermal study."""
from __future__ import annotations

from fractions import Fraction
from itertools import combinations, product
from statistics import fmean, pstdev
from time import perf_counter

import torch
from torch import nn

from phm_design.io import digest
from phm_design.mechanism_network import build_classifier
from phm_design.mechanism_torch_components import build_component


SEEDS = (17, 29, 43)
STEPS, WIDTH, CAP, LR = 32, 8, 4096, .01
FIXED, FULL = "transient_tcn", "full"
_TEMPORAL = (FIXED, "slow_dynamics_ssm", "multiscale_temporal")
_FAMILIES = _TEMPORAL + ("shared_group_encoder", "equipment_topology_gnn",
                         "conditional_state_transition", "differentiable_physics",
                         "physics_residual_learner")
DATA = {"_".join(c): c for n in range(1, 4) for c in combinations(_TEMPORAL, n)}
DATA.update(linear=("linear",), mlp=("mlp",))
DROPS = {FULL: (), **{"drop_" + name: (name,) for name in _FAMILIES}}
DROPS["drop_differentiable_physics"] = ("differentiable_physics", "physics_residual_learner")
SCORES = ("macro_f1", "recall", "far")


class DataOnly(nn.Module):
    """No relation or group information. Every branch sees all five channels."""
    def __init__(self, names, mean, scale):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        self.branches = nn.ModuleList()
        for name in names:
            if name == "linear":
                encoder = nn.Linear(len(mean), WIDTH)
            elif name == "mlp":
                encoder = nn.Sequential(nn.Linear(len(mean), WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
            else:
                encoder = build_component(name, input_channels=len(mean), hidden_size=WIDTH)
            self.branches.append(encoder)
        self.head = nn.Linear(WIDTH * len(names), 2)
        self.topology = dict(branches=list(names), channels=len(mean), hidden_size=WIDTH,
                             classes=2, readout="temporal_mean")

    def forward(self, x):
        z = (x - self.mean) / self.scale
        return self.head(torch.cat([branch(z) for branch in self.branches], dim=-1).mean(dim=1))


def build(candidate, fold):
    if candidate in DATA:
        model = DataOnly(DATA[candidate], fold["mean"], fold["scale"])
    else:
        dropped = DROPS[candidate]
        plan = fold["plan"].copy()
        plan.pop("plan_sha256")
        plan["candidates"] = [r for r in plan["candidates"] if r["component_id"] not in dropped]
        plan["plan_sha256"] = digest(plan)
        model = build_classifier(plan, classes=2, hidden_size=WIDTH,
                                 mean=fold["mean"], scale=fold["scale"])
        active = {row["component_id"] for row in model.topology["branches"]}
        if active != set(_FAMILIES).difference(dropped):
            raise ValueError("INCOMPLETE_TOPOLOGY")
    count = sum(p.numel() for p in model.parameters())
    if count > CAP:
        raise ValueError("TRIAL_PARAMETER_LIMIT")
    return model, count


def check_state(model):
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("NONFINITE_STATE")


def fit(candidate, fold, x, y, seed):
    torch.manual_seed(seed)
    model, count = build(candidate, fold)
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
    return model.eval(), dict(candidate=candidate, seed=seed, parameters=count, seconds=elapsed,
                              last_train_loss=loss.item())


def _rates(tn, fp, fn, tp):
    # Compute from counts until the entire device/seed average is known.
    # Otherwise exact ties can spuriously differ by a floating-point ULP.
    return dict(macro_f1=Fraction(tn, 2 * tn + fp + fn) + Fraction(tp, 2 * tp + fp + fn),
                recall=Fraction(tp, tp + fn), far=Fraction(fp, fp + tn))


def _averages(rows):
    rates = [_rates(r["tn"], r["fp"], r["fn"], r["tp"]) for r in rows]
    return {k: float(sum(r[k] for r in rates) / len(rates)) for k in SCORES}


def metrics(y, pred):
    if (len(y) != len(pred) or set(y) != {0, 1} or not set(pred) <= {0, 1}):
        raise ValueError("INVALID_BINARY_VECTOR")
    tn, fp, fn, tp = [sum(pair == (a, b) for pair in zip(y, pred))
                      for a, b in product((0, 1), repeat=2)]
    rates = _rates(tn, fp, fn, tp)
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, **{k: float(v) for k, v in rates.items()})


@torch.inference_mode()
def predict(model, name, group):
    x, y = group
    logits = model(torch.from_numpy(x))
    if not torch.isfinite(logits).all():
        raise ValueError("NONFINITE_LOGITS")
    pred = logits.argmax(1).tolist()
    return dict(device=name, y=y.tolist(), pred=pred, **metrics(y.tolist(), pred))


def summarize(rows, devices):
    grid = {(r["device"], r["seed"]): r for r in rows}
    if (len(grid) != len(rows) or set(grid) != set(product(devices, SEEDS))
            or len({r["parameters"] for r in rows}) != 1):
        raise ValueError("INCOMPLETE_PAIRED_GRID")
    means = _averages(rows)
    by_device = {d: _averages([grid[d, s] for s in SEEDS]) for d in devices}
    sd = {k: pstdev(fmean(grid[d, s][k] for d in devices) for s in SEEDS) for k in SCORES}
    return dict(**means, by_device=by_device, seed_sd=sd,
                worst_device_f1=min(v["macro_f1"] for v in by_device.values()),
                parameters=rows[0]["parameters"])


def rank(summaries):
    def key(name):
        row = summaries[name]
        return -row["macro_f1"], -row["worst_device_f1"], row["parameters"], name
    return sorted(summaries, key=key)


def compare(d, b):
    change = {k: d[k] - b[k] for k in SCORES + ("worst_device_f1",)}
    ok = (change["macro_f1"] > 0 and change["worst_device_f1"] >= 0
          and change["recall"] >= 0 and change["far"] <= 0)
    return dict(delta=change, supported=ok)


def paired(left, right):
    """Scores of exactly matched predictions, including all disagreeing pairs."""
    def index(rows):
        return {(r["device"], r["seed"]): r for r in rows}

    a, b = index(left), index(right)
    if len(a) != len(left) or len(b) != len(right) or set(a) != set(b):
        raise ValueError("UNPAIRED_ROWS")
    results = []
    for key in sorted(a):
        if a[key]["y"] != b[key]["y"]:
            raise ValueError("UNPAIRED_LABELS")
        delta = {k: a[key][k] - b[key][k] for k in SCORES}
        results.append(dict(device=key[0], seed=key[1], **delta))
    lmean, rmean = _averages(left), _averages(right)
    return dict(mean={k: lmean[k] - rmean[k] for k in SCORES}, pairs=results)
