"""Machine-readable observation contract and train-only task compiler."""
from __future__ import annotations

import numpy as np

from ..composition.protocol import _array, _check, _document, _enum, _object
from ..industrial_contracts.contracts import IDENT
from ..io import digest
from ..semantics.capability import CAPABILITIES
from .clock import _validate_sources


MIN_WINDOWS = 64
MAX_FIT = 8192


def schema():
    text = {"type": "string", "pattern": r"\S", "maxLength": 1024}
    name = {"type": "string", "pattern": IDENT.pattern}
    labels = {"type": "object", "propertyNames": name, "additionalProperties": text}
    source = _object({"file": {**text, "maxLength": 255}, "group": name,
                      "channels": _array(name, 1, 16, unique=True)})
    return _document("discovery", "无标签多路同步观测", {
        "title": text, "context": text, "unit": text,
        "clock": _enum("minute_second", "elapsed_seconds"),
        "time_confirmed": {"type": "boolean"}, "clock_note": text,
        "origin": _enum("measured", "synthetic"),
        "sources": _array(source, 1, 16), "group_labels": labels, "channel_labels": labels,
        "channel_entities": {"type": "object", "propertyNames": name, "additionalProperties": name},
        "label": {"const": None},
    }, optional=("channel_entities",))


def validate(config):
    rules = schema()
    _check(config, rules, "discovery")
    ids = _validate_sources(config["sources"])
    for field, keys in (("channel_labels", ids), ("group_labels", [s["group"] for s in config["sources"]])):
        if set(config[field]) != set(keys):
            raise ValueError("DISCOVERY_LABEL_KEYS: " + field)
        for k, v in config[field].items():
            _check(v, rules["properties"][field]["additionalProperties"], field + "/" + k)
    if "channel_entities" in config:
        if set(config["channel_entities"]) != set(ids):
            raise ValueError("DISCOVERY_ENTITY_KEYS")
        for key, entity in config["channel_entities"].items():
            _check(entity, rules["properties"]["channel_entities"]["additionalProperties"], key)
    return ids


def starts(segments, spec):
    """All rows of one context, including skipped forecast steps, must be in one segment."""
    width = spec["width"]
    idx = np.arange(0, max(0, len(segments)-width+1), spec["stride"])
    return idx[segments[idx] == segments[idx+width-1]]


def compile_plan(info, segments, event_models):
    """Compile masks and targets from TRAIN correlations. No device-specific channel names."""
    if info["scope"] != "TRAIN_ONLY" or len(segments) != info["records"]:
        raise ValueError("DISCOVERY_TRAIN_ONLY")
    ids = [c["id"] for c in info["channels"]]
    tasks, rejected = [], []
    lag_gates = {"forecast_1": 0.15, "forecast_4": 0.40, "masked_2": 0.15, "cross_1": 0.25}
    for j, channel in enumerate(info["channels"]):
        name = ids[j]
        lags = {r["lag"]: r["level_r"] for r in channel["lags"] if r["pairs"] >= MIN_WINDOWS}
        near = max(abs(lags.get(k) or 0) for k in (1, 2))
        far = abs(lags.get(4) or 0)
        peers = [i for i in range(len(ids)) if i != j]
        cor = info["level_correlation"][j]
        best = max(peers, key=lambda i: abs(cor[i] or 0), default=None)
        assoc = abs(cor[best] or 0) if best is not None else 0
        low = 2 <= channel["unique"] <= 16 and (channel["repeat_fraction"] or 0) >= 0.60
        for kind, horizon, evidence, score, tag in (
            ("forecast", 1, "max_abs_lag_1_2", near, "last_value"),
            ("forecast", 4, "abs_lag_4", far, "local_order"),
            ("masked", 2, "max_abs_lag_1_2", near, "local_order"),
            ("cross", 1, "max_abs_peer", assoc, "channel_interaction"),
        ):
            suffix = f"{kind}_{horizon}"
            task = dict(id=f"{name}/{suffix}", channel=name, kind=kind, horizon=horizon,
                        evidence=evidence, score=score, minimum=lag_gates[suffix])
            if score < task["minimum"]:
                reason = "CONSTANT" if channel["unique"] == 1 else "INSUFFICIENT_ASSOCIATION"
                rejected.append(dict(**task, reason=reason))
                continue
            if kind == "forecast":
                visible, targets = list(range(8)), [7+horizon]
                note = f"利用最近 8 个观测时刻预测后续第 {horizon} 点。"
                usage = "past_only"
            elif kind == "masked":
                visible, targets = [0, 1, 2, 3, 6, 7, 8, 9], [4, 5]
                note = "所有通道同步遮挡连续两点。使用左右各 4 点，仅限离线补全评估。"
                usage = "offline_two_sided"
            else:
                visible, targets = [0], [0]
                task["peer"] = ids[best]
                note = "完全移除目标列，利用同一时刻其余通道估计读数。"
                usage = "synchronous_peers"
            spec = dict(**task, visible_rows=visible, target_rows=targets, availability=usage,
                        width=1+max(visible+targets), stride=len(targets),
                        inputs=[ids[i] for i in peers] if kind == "cross" else ids,
                        preferred_information=tag, grid_candidate=low, reason=note,
                        loss="standardized_mse", validation_metric="mae")
            count = len(starts(segments, spec))
            if count < MIN_WINDOWS:
                rejected.append(dict(**task, reason="SHORT_TRAIN", windows=count))
                continue
            spec.update(training_windows=count, fit_windows=min(count, MAX_FIT))
            tasks.append(spec)
    assert all(t["preferred_information"] in CAPABILITIES for t in tasks)
    changes = [dict(channel=k, kind="transition", horizon=1, visible_rows=[0, 1, 2, 3],
                    inputs=[k], target_rows=[4], target="value[4] != value[3]",
                    validation_metric="brier", availability="past_only",
                    preferred_information="local_order") for k in event_models["channels"]]
    return dict(schema="phm.autogen.discovery-plan.v1", scope="TRAIN_ONLY", ids=ids,
                structure_sha256=digest(info), tasks=tasks, rejected=rejected,
                events=changes, rejected_events=event_models["skipped"],
                min_windows=MIN_WINDOWS, max_fit_windows=MAX_FIT, gates=lag_gates,
                grid_rule=dict(min_levels=2, max_levels=16, min_repeat=0.60),
                row_offsets="zero_based_in_window", horizon_unit="records", labels_used=False,
                automatic_deployment=False, fault_classification="NO_INDEPENDENT_LABELS",
                lifetime_prediction="NO_END_OF_LIFE_OR_CENSORING")
