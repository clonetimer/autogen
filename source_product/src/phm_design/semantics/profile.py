"""Measure TRAIN or UNLABELED separately. Do not infer utility from variation."""
from collections import Counter
from math import fsum, sqrt

from ..io import digest


def _channel(spec, index, data, sequence):
    def vectors():
        for window in data:
            yield [p[index] for p in window] if sequence else [window[index]]

    count = flat = tail_changes = 0
    minimum, maximum = float("inf"), float("-inf")
    sums, diffs, groups = [], [], {}
    for x in vectors():
        lo, hi = min(x), max(x)
        minimum, maximum = min(minimum, lo), max(maximum, hi)
        sums.append(fsum(x))
        count += len(x)
        if sequence:
            flat += lo == hi
            tail_changes += x[-1] != x[-2]
            diffs.append(fsum(abs(a - b) for a, b in zip(x[1:], x)))
            # Equal multiset and endpoints imply equal direct V7 statistics in exact arithmetic.
            key = digest([x[0], x[-1], sorted(x)])
            groups.setdefault(key, set()).add(digest(x))
    mean = fsum(sums) / count
    var = fsum((v - mean) ** 2 for x in vectors() for v in x) / count
    return dict(channel=spec["name"], unit=spec["unit"], observations=count,
                min=minimum, max=maximum, mean=mean, std=sqrt(var),
                constant_windows=flat if sequence else None,
                last_pair_changes=tail_changes if sequence else None,
                mean_abs_step=fsum(diffs)/(count-len(data)) if sequence else None,
                same_statistics_different_order=sum(len(g) > 1 for g in groups.values())
                if sequence else None)


def profile(cards, rows, values, *, role="TRAIN"):
    """Summarize observations separately from fold-local normalization."""
    if not rows or role not in ("TRAIN", "UNLABELED") or any(row["role"] != role for row in rows):
        raise ValueError("PROFILE_TRAIN_ONLY")
    spec = cards["data"]["input"]
    data = [values[r["record_id"]] for r in rows]
    sequence = spec["layout"] == "sequence"
    devices = Counter(row["physical_id"] for row in rows)
    envs = Counter(row["environment_id"] for row in rows)
    channels = [_channel(c, i, data, sequence) for i, c in enumerate(spec["channels"])]
    return dict(schema="phm.autogen.observed-profile.v1", scope=role + "_ONLY",
                records=len(rows), devices=len(devices), environments=len(envs),
                records_per_device=dict(min=min(devices.values()), max=max(devices.values())),
                channels=channels, labels_used=False, predictive_value_established=False)


def measured_issues(observed, needs):
    by_name = {c["channel"]: c for c in observed["channels"]}
    for i, req in enumerate(needs["requirements"]):
        for name in req["channels"]:
            channel = by_name.get(name)
            if channel is None:
                continue
            temporal = req["information"] in {"local_order", "dispersion", "net_change"}
            if (channel["min"] == channel["max"] or
                    temporal and channel["constant_windows"] == observed["records"]):
                yield dict(code="NO_OBSERVED_VARIATION", path=f"/needs/requirements/{i}/channels",
                           detail=f"{name} 在已提交读数或各窗口内没有可区分的变化，无法支持 {req['information']}。",
                           action="检查测点冻结、量程、导出精度及工况覆盖，补采能区分状态的样本。",
                           severity="BLOCK" if req["priority"] == "required" else "WARN")
