"""Apply V10 visibility constraints before materializing V9 cross-channel windows."""
from __future__ import annotations

from ..discovery.workflow import _prepare, _read, _split
from ..io import digest
from .graph import build, policy, seal
from .protocol import validate
from .statistics import discover


_RATE_TOLERANCE = 0.05


def _bind(card, config, clock):
    """A recording may supply only a subset of a larger equipment inventory."""
    channels = {c["id"]: c for c in card["channels"]}
    rate = clock["nominal_hz"]
    for key in clock["channels"]:
        if key not in channels:
            raise ValueError(f"CROSS_CHANNEL: {key}")
        if channels[key]["unit"] != config["unit"]:
            raise ValueError(f"CROSS_UNIT: {key}")
        hz = channels[key]["hz"]
        if not hz * (1-_RATE_TOLERANCE) <= rate <= hz * (1+_RATE_TOLERANCE):
            raise ValueError(f"CROSS_RATE: {key}")


def _decide(task, guard, ids, corr):
    """Re-rank in original column order, using only visible peers on this recording."""
    name = task["channel"]
    visible = set(guard["allowed"]) if guard["state"] == "ready" else set()
    keep = [k for k in task["inputs"] if k in visible]
    removed = [k for k in task["inputs"] if k not in visible]
    scores = {k: abs(corr[ids.index(k)] or 0.) for k in keep}
    best = max(keep, key=scores.get, default=None)
    score = scores.get(best, 0.)
    if guard["state"] != "ready":
        state, reason = "rejected", "POLICY_" + guard["state"].upper()
    elif not keep:
        state, reason = "rejected", "NO_RECORDED_PEER"
    elif score < task["minimum"]:
        state, reason = "rejected", "INSUFFICIENT_ASSOCIATION_AFTER_MASK"
    elif removed:
        state, reason = "filtered", "MASK_APPLIED"
    else:
        state, reason = "retained", "UNCHANGED"
    return dict(id=task["id"], channel=name, state=state, inputs=keep, removed=removed,
                reason=reason, reason_edges=guard["reason_edges"], original_peer=task["peer"],
                original_score=task["score"], peer=best, score=score, minimum=task["minimum"])


def cross_plan(card, folder, config):
    """Recompute TRAIN evidence and compile same-instant cross tasks only.

    Retain the full raw column order in plan.ids for V9 windows. Only each
    accepted task's inputs are visible. Rejected decisions retain the remaining
    candidate IDs and scores for audit. No fallback if no candidates survive.
    The file validator checks the entire input, but only the training prefix
    contributes observations, correlation gates, timestamps and their digests.
    """
    validate(card)
    series, clock = _read(folder, config)
    _bind(card, config, clock)
    ids, a = clock["channels"], clock["train_end"]
    train = _split(series, 0, a)
    info, _, raw = _prepare(train, config, ids)
    obs = discover(ids, [config["unit"]] * len(ids), train[1], train[2], train_end=a)
    graph = build(card, obs)
    rules = policy(graph)
    guards = {g["channel"]: g for g in rules["targets"]}
    plan = dict(raw, tasks=[], events=[], rejected_events=[],
                rejected=[r for r in raw["rejected"] if r["kind"] == "cross"])
    decisions = []
    for task in raw["tasks"]:
        if task["kind"] != "cross":
            continue
        name = task["channel"]
        decision = _decide(task, guards[name], ids, info["level_correlation"][ids.index(name)])
        decisions.append(decision)
        if decision["state"] == "rejected":
            plan["rejected"].append(dict(id=task["id"], kind="cross", horizon=1, channel=name,
                                         reason=decision["reason"], evidence=task["evidence"],
                                         score=decision["score"], minimum=task["minimum"]))
        else:
            plan["tasks"].append(dict(task, inputs=decision["inputs"].copy(), peer=decision["peer"],
                                      score=decision["score"], reason="使用当前记录中允许的同刻测点估计目标列。"))
    report = dict(schema="phm.autogen.guarded-cross.v1", scope="TRAIN_ONLY",
                  graph_sha256=graph["artifact_sha256"], policy_sha256=rules["artifact_sha256"],
                  config_sha256=digest(config), original_plan_sha256=digest(raw),
                  observations_sha256=obs["artifact_sha256"], train_end=a,
                  train_clock_sha256=clock["train_clock_sha256"], nominal_hz=clock["nominal_hz"],
                  rate_tolerance_fraction=_RATE_TOLERANCE, time_confirmed=config["time_confirmed"],
                  original_count=len(decisions), accepted_count=len(plan["tasks"]),
                  decisions=decisions, plan=plan, production_approved=False)
    return seal(report)
