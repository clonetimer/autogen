"""Predeclared matched-control experiment on an order-only synthetic task.

The 32-point window consists of one zero block, five identical four-sample
periods and two zero blocks. Both classes have two +a and two -a per period.
A width-three convolution with dilation four sees only triples of aligned
phases. The multiset of triples is identical across the two classes, including
causal padding. After any pointwise nonlinearity and temporal mean this control
cannot separate the pair in exact arithmetic. Dilation one can see adjacency.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from statistics import fmean, stdev

from phm_design.composition.protocol import default_components
from phm_design.io import digest

SEEDS = (11, 29, 47)
LABELS = ("paired", "interleaved")
# Four pairs per device, with distinct gains in multiples of 1/64.
_TRAIN = (("sourceA", 48), ("sourceB", 60), ("sourceC", 72))
_HELD = (("lowerGain", 36), ("middleGain", 54), ("higherGain", 96))


def _cards(seed):
    library = default_components()
    matched = deepcopy(next(item for item in library["items"] if item["id"] == "conv"))
    matched["id"] = "phase_aligned"
    matched["nodes"][0]["args"]["dilation"] = 4
    library["items"].append(matched)
    return {
        "data": {
            "schema": "phm.autogen.data.v1", "project_id": "order_probe",
            "asset": {"type_id": "synthetic_pulse", "family": "fixture"},
            "input": {"layout": "sequence", "time_field": "time_utc", "window_samples": 32,
                      "channels": [{"name": "pulse", "modality": "amplitude", "unit": "1",
                                    "sampling_hz": 32, "available_at_decision": True}]},
            "data": {"origin": "synthetic", "license": "generated_probe_only",
                     "split": "physical_group", "embargo_seconds": 0},
        },
        "task": {
            "schema": "phm.autogen.task.v1",
            "task": {"kind": "classification", "target": "order_class",
                     "definition": "区分四点周期内同号成对与正负交替的波形。",
                     "label_source": "合成器的周期类型", "labels": list(LABELS)},
            "objective": {"metric": "worst_recall_specificity"},
        },
        "components": library,
        "strategy": {
            "schema": "phm.autogen.strategy.v1", "mode": "initial", "optimizer": "adam",
            "steps": 32, "learning_rate": 0.03, "seed": seed, "max_candidates": 5,
            "max_nodes": 12, "max_depth": 2, "allow_parallel": True,
            "max_parameters": 1024, "max_macs": 100_000, "max_memory_mb": 64,
            "max_fit_seconds": 120,
        },
    }


def _graph(*wiring):
    nodes = [{"id": f"n{i}", "component": name, "inputs": list(refs)}
             for i, (name, *refs) in enumerate(wiring)]
    return {"schema": "phm.autogen.network.v1", "nodes": nodes, "output": nodes[-1]["id"]}


def _graphs():
    return {
        "mean": _graph(("mean", "input"), ("head", "n0")),
        "statistics": _graph(("stats", "input"), ("head", "n0")),
        "local": _graph(("conv", "input"), ("mean", "n0"), ("head", "n1")),
        "matched": _graph(("phase_aligned", "input"), ("mean", "n0"), ("head", "n1")),
        "parallel": _graph(("conv", "input"), ("mean", "n0"), ("mean", "input"),
                           ("concat", "n1", "n2"), ("head", "n3")),
    }


def _batch(devices, role):
    """A digest identifies the synthetic array directly. There are no raw CSV files."""
    rows, values = [], {}
    for device, base in devices:
        for i in range(4):
            a = (base + i) / 64 * (-1 if i % 2 else 1)
            for j, period in enumerate(((a, a, -a, -a), (a, -a, a, -a))):
                index = 2 * i + j
                rid = f"record_{device}_{index}"
                window = [[v] for v in (0.0,) * 4 + period * 5 + (0.0,) * 8]
                values[rid] = window
                rows.append({
                    "record_id": rid, "role": role, "physical_id": device, "label": LABELS[j],
                    "session_id": f"session_{device}", "environment_id": "synthetic",
                    "start_utc": f"2026-01-01T00:00:{index:02d}Z",
                    "end_utc": f"2026-01-01T00:00:{index+1:02d}Z",
                    "source_sha256": digest(window),
                })
    return rows, values


def _swap(window):
    """Exchange the middle two values per period without consulting its label."""
    return [window[i+j] for i in range(0, len(window), 4) for j in (0, 2, 1, 3)]


def _scores(held, predictions):
    from phm_design.industrial.neural_search import fold_metrics, summarize_folds

    groups = defaultdict(list)
    for row, result in zip(held, predictions, strict=True):
        groups[row["physical_id"]].append((LABELS.index(row["label"]), LABELS.index(result)))
    folds = [fold_metrics(device, [y for y, _ in pairs], [p for _, p in pairs])
             for device, pairs in sorted(groups.items())]
    return {**summarize_folds(folds), "devices": folds}


def _summary(values):
    return {"mean": fmean(values), "seed_sd": stdev(values), "values": values}


def _run():
    from phm_design.composition.compiler import analyze
    from phm_design.composition.learning import fit, predict

    cards = _cards(SEEDS[0])
    specs = {name: analyze(cards, graph) for name, graph in _graphs().items()}
    for field in ("parameters", "macs", "input_shape", "output_shape"):
        if specs["local"][field] != specs["matched"][field]:
            raise ValueError("PROBE_MATCHED_BUDGET")
    train, values = _batch(_TRAIN, "TRAIN")
    frozen = []
    for seed in SEEDS:
        inputs = _cards(seed)
        for name, spec in specs.items():
            artifact, audit = fit(inputs, spec, train, values)
            frozen.append((inputs, name, artifact, audit))

    if len({audit["train_sha256"] for _, _, _, audit in frozen}) != 1:
        raise ValueError("PROBE_TRAIN_MISMATCH")

    # There is deliberately no ranking or refit using these held-out observations.
    held, observations = _batch(_HELD, "VALIDATION")
    for key in ("physical_id", "source_sha256", "session_id", "record_id"):
        if not {r[key] for r in train}.isdisjoint(r[key] for r in held):
            raise ValueError("PROBE_ROLE_OVERLAP")
    windows = [observations[row["record_id"]] for row in held]
    swapped = [_swap(x) for x in windows]
    runs = {name: [] for name in specs}
    for inputs, name, artifact, audit in frozen:
        normal = predict(inputs, artifact, windows)
        changed = predict(inputs, artifact, swapped)
        runs[name].append({
            "seed": inputs["strategy"]["seed"], "artifact_sha256": artifact["artifact_sha256"],
            "train_sha256": audit["train_sha256"], "estimated_bytes": audit["estimated_bytes"],
            "intact": _scores(held, normal),
            "swapped_vs_original_labels": _scores(held, changed),
            "prediction_flip_rate": fmean(a != b for a, b in zip(normal, changed, strict=True)),
        })
    cases = {}
    for name, spec in specs.items():
        scores = runs[name]
        cases[name] = {
            **{key: spec[key] for key in ("graph", "graph_sha256", "parameters", "macs")},
            "runs": scores,
            "worst_endpoint": _summary([s["intact"]["worst_endpoint"] for s in scores]),
            "balanced_accuracy": _summary([s["intact"]["macro_balanced_accuracy"] for s in scores]),
            "swapped_vs_original_balanced_accuracy": _summary([
                s["swapped_vs_original_labels"]["macro_balanced_accuracy"] for s in scores]),
        }
    return {
        "schema": "phm.autogen.composition-probe.v1", "scope": "SYNTHETIC_FIXED_DEVICE_HOLDOUT",
        "seeds": list(SEEDS), "cards_at_first_seed": cards, "actual_fit_calls": len(frozen),
        "train": {"devices": dict(_TRAIN), "windows": len(train), "rows_sha256": digest(train)},
        "held": {"devices": dict(_HELD), "windows": len(held), "rows_sha256": digest(held)},
        "metric": "按设备分别计算后，取召回率和特异度的最低值。另报设备等权的平均平衡准确率。",
        "fixture": "每台设备四对样本。幅值为设备基数加对序号后除以 64，从第零对开始，奇数对翻转符号。"
                   "窗前四点和末八点为零，中间五组四点按类别取 ++-- 或 +-+-。",
        "hypothesis": "一阶相邻关系可区分两类。等参数等估算乘加量的间隔 4 卷积只见同相位。",
        "counterfactual": "逐周期交换中间两点会翻转真实类别。相对原标签的分数衡量对顺序的敏感性。",
        "limits": "仅测固定合成设备。三个种子的样本标准差只反映初始化波动。"
                  "乘加量为单窗估算，未匹配实际延迟。没有用留出结果选型，不推断真实设备性能。",
        "selected_on_holdout": False, "production_approved": False, "cases": cases,
    }


def run():
    import torch

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        return _run()
    finally:
        torch.set_num_threads(threads)


def main(argv=None):
    parser = argparse.ArgumentParser(description="检验局部时序组件的合成机制对照")
    parser.add_argument("--output", type=Path, required=True, help="新的 JSON 文件")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("输出已存在")
    report = run()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
