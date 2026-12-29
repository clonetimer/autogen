"""Select and train a peak-phase classifier on four synthetic TRAIN feeders."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from examples.composition.paired import make_paired
from phm_design.composition import read_cards, samples
from phm_design.composition.documents import write_json
from phm_design.io import digest, read_json, seal, sha_file
from phm_design.mechanism_selection import select_components


_LIMITS = {"max_parameters": 3_000_000, "max_latency_ms": 100.0}


def _knowledge(data, source_sha256):
    """The synthetic dictionary documents measurements only. Infer links from TRAIN."""
    channels = [dict(id=c["name"], label=c["name"], unit=c["unit"], hz=c["sampling_hz"],
                     role="sensor", use="input") for c in data["input"]["channels"]]
    return dict(
        schema="phm.autogen.mechanism.v1", id=data["project_id"], title="合成给料机",
        context="周期结束时判断负荷峰时段。仅使用电机电流和螺杆转速。",
        split="按物理设备分组，每台 TRAIN 设备独立分析，相邻增量不跨周期。",
        entities=[dict(id="feeder", label="给料机", kind=data["asset"]["type_id"])],
        channels=channels,
        evidence=[dict(id="dictionary", kind="document", scope="REFERENCE",
                       source="examples.composition.paired.make_paired / phase/cards/data.json",
                       sha256=source_sha256, note="合成测点字典，仅声明采样率、单位和测点归属。")],
        relations=[dict(id="measures." + c["id"], kind="measures", inputs=["feeder"],
                        outputs=[c["id"]], evidence=["dictionary"],
                        condition="模拟给料周期", note="合成数据字典中登记的测量通道。")
                   for c in channels],
        exclude_fields=["target", "load_peak_phase", "physical_id", "record_id", "session_id",
                        "environment_id", "start_utc", "end_utc", "time_utc"],
    )


def common_plan(plans):
    """Require unanimity and retain every group's evidence under its own identity."""
    if len(plans) != 4:
        raise ValueError("FOUR_TRAIN_GROUPS_REQUIRED")
    signatures = {}
    for group, plan in sorted(plans.items()):
        if plan["plan_sha256"] != digest({k: v for k, v in plan.items() if k != "plan_sha256"}):
            raise ValueError("GROUP_PLAN_DIGEST")
        if (plan["data_role"] != "TRAIN" or plan["task"] != "classification"
                or plan["resource_limits"] != _LIMITS):
            raise ValueError("GROUP_PLAN_CONTRACT")
        signatures[group] = {(c["component_id"], tuple(c["channels"])): c
                             for c in plan["candidates"] if c["status"] == "ELIGIBLE"}
    inputs = {tuple(p["input_channels"]) for p in plans.values()}
    keys = next(iter(signatures.values())).keys()
    if len(inputs) != 1 or not keys or any(s.keys() != keys for s in signatures.values()):
        raise ValueError("GROUP_DISAGREEMENT")
    # Four distinct names alone cannot establish four independent sources.
    cards = {p.get("card_sha256") for p in plans.values()}
    prefixes = {p.get("train_sha256") for p in plans.values()}
    if len(cards) != 1 or not all(cards) or len(prefixes) != len(plans) or not all(prefixes):
        raise ValueError("GROUP_SOURCE_MISMATCH")
    candidates = []
    for key in sorted(keys):
        # The weakest device bounds support. Never pool increments across machines.
        candidates.append(dict(
            component_id=key[0], channels=list(key[1]), status="ELIGIBLE",
            sample_count=min(s[key]["sample_count"] for s in signatures.values()),
            relation_ids=[f"{group}.{edge}" for group, s in signatures.items()
                          for edge in s[key]["relation_ids"]],
        ))
    result = dict(schema="phm.autogen.mechanism-selection.v1", task="classification",
                  data_role="TRAIN", resource_limits=dict(_LIMITS), input_channels=list(inputs.pop()),
                  candidates=candidates, group_plan_sha256={g: p["plan_sha256"] for g, p in plans.items()},
                  support_rule="minimum_per_device", production_approved=False)
    return {**result, "plan_sha256": digest(result)}


def _select(card, rows, values):
    ids = [c["id"] for c in card["channels"]]
    units = [c["unit"] for c in card["channels"]]
    groups = {}
    for device in sorted({r["physical_id"] for r in rows}):
        members = [r for r in rows if r["physical_id"] == device]
        windows = np.asarray([values[r["record_id"]] for r in members])
        if windows.shape != (12, 16, 2) or any(r["role"] != "TRAIN" for r in members):
            raise ValueError("INVALID_FEEDER_TRAIN_GROUP")
        segments = np.repeat(np.arange(len(windows)), windows.shape[1])
        sample = (ids, units, np.concatenate(windows), segments, len(segments), device)
        plan = select_components(card, sample, task="classification", data_role="TRAIN",
                                 resource_limits=_LIMITS)
        groups[device] = dict(train_rows=len(segments), plan=plan,
                              source_files={r["record_id"] + ".csv": r["source_sha256"] for r in members})
    common = common_plan({k: g["plan"] for k, g in groups.items()})
    if common["input_channels"] != ids:
        raise ValueError("FEEDER_INPUT_ORDER")
    return groups, common


def _fit(out, plan, windows, targets, labels, strategy):
    import torch
    from phm_design.mechanism_network import build_classifier

    # Save the fitted transform alongside the class order for reconstruction.
    mean, std = windows.mean(axis=(0, 1)), windows.std(axis=(0, 1))
    if not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("INVALID_TRAIN_SCALE")
    write_json(out / "transform.json", dict(channels=plan["input_channels"], labels=labels,
                                            mean=mean.tolist(), std=std.tolist()))
    x = torch.tensor((windows - mean) / std, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.long)
    torch.random.default_generator.manual_seed(strategy["seed"])
    model = build_classifier(plan, classes=len(labels), hidden_size=8).cpu()
    initial = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=strategy["learning_rate"])
    for _ in range(strategy["steps"]):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        if not torch.isfinite(loss):
            raise ValueError("NONFINITE_TRAIN_LOSS")
        loss.backward()
        optimizer.step()
    if all(torch.equal(p, old) for p, old in zip(model.parameters(), initial)):
        raise ValueError("NO_PARAMETER_UPDATE")
    write_json(out / "topology.json", model.topology)
    torch.save(model.state_dict(), out / "weights.pt")
    topology = read_json(out / "topology.json")
    restored = build_classifier(read_json(out / "plan.json"), classes=topology["classes"],
                                hidden_size=topology["hidden_size"])
    if restored.topology != topology:
        raise ValueError("TOPOLOGY_RELOAD_MISMATCH")
    restored.load_state_dict(torch.load(out / "weights.pt", map_location="cpu", weights_only=True))
    transform = read_json(out / "transform.json")
    replay = torch.tensor((windows - transform["mean"]) / transform["std"], dtype=torch.float32)
    with torch.no_grad():
        logits = model.eval()(x)
        if not torch.isfinite(logits).all() or not torch.equal(logits, restored.eval()(replay)):
            raise ValueError("RELOAD_LOGITS_MISMATCH")
    return dict(parameters_updated=True, reload_logits_equal=True, weights_sha256=sha_file(out / "weights.pt"),
                train_logits_sha256=digest(logits.tolist()), parameters=topology["parameters"],
                branches=[b["component_id"] for b in topology["branches"]])


def run(out):
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as temp:
        # The generator also writes a held-out split. Only open the phase TRAIN index
        # and its listed waveforms. Never enumerate the signals directory.
        root = Path(temp) / "paired"
        make_paired(root)
        phase = root / "phase"
        cards = read_cards(phase / "cards")
        rows, values = samples(cards, phase / "samples", role="TRAIN")
        index_sha = sha_file(phase / "samples/train.csv")
        card = _knowledge(cards["data"], sha_file(phase / "cards/data.json"))
    groups, plan = _select(card, rows, values)
    write_json(out / "knowledge.json", card)
    write_json(out / "groups.json", groups)
    write_json(out / "plan.json", plan)
    windows = np.asarray([values[r["record_id"]] for r in rows])
    labels = cards["task"]["task"]["labels"]
    targets = [labels.index(r["label"]) for r in rows]
    strategy = cards["strategy"]
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            fit = _fit(out, plan, windows, targets, labels, strategy)
    finally:
        torch.set_num_threads(threads)
    summary = dict(schema="phm.autogen.mechanism-feeder-demo.v1", origin="synthetic",
                   task="load_peak_phase", train_groups=sorted(groups), train_windows=len(rows),
                   train_index_sha256=index_sha, plan_sha256=plan["plan_sha256"],
                   optimizer="adam", steps=strategy["steps"], learning_rate=strategy["learning_rate"],
                   seed=strategy["seed"], device="cpu", validation_read=False,
                   independent_performance_measured=False, production_approved=False, **fit)
    write_json(out / "summary.json", summary)
    seal(out, ["knowledge.json", "groups.json", "plan.json", "topology.json",
               "transform.json", "weights.pt", "summary.json"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="新的结果目录")
    try:
        print(json.dumps(run(parser.parse_args().out), indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
