"""Unlabeled waveforms to auditable, within-condition sampling for human review."""
from collections import defaultdict
from math import fsum, sqrt
from pathlib import Path
from statistics import median

from ..composition.documents import load_file
from ..composition.protocol import default_components
from ..io import digest
from .annotations import blank_annotations
from .capability import capabilities
from .intake import load_unlabeled
from .profile import profile
from .protocol import assess_unlabeled


_FEATURES = {"mean": "均值", "rms": "均方根", "std": "标准差",
             "peak_to_peak": "峰峰值", "mean_abs_step": "相邻变化幅度"}


def read_wave_case(path):
    root = Path(path)
    return load_file(root / "cards/data.json"), load_file(root / "info/observations.json")


def _metrics(name, x):
    n = len(x)
    avg = fsum(x)/n
    return dict(channel=name, mean=avg, rms=sqrt(fsum(v*v for v in x)/n),
                std=sqrt(fsum((v-avg)**2 for v in x)/n), peak_to_peak=max(x)-min(x),
                mean_abs_step=fsum(abs(a-b) for a, b in zip(x[1:], x))/(n-1))


def _groups(rows, values, names):
    partitions = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["record_id"]):
        partitions[(row["physical_id"], row["environment_id"])].append(row)
    for key in sorted(partitions):
        group = partitions[key]
        features = {}
        for row in group:
            rid = row["record_id"]
            features[rid] = [_metrics(name, x) for name, x in zip(names, zip(*values[rid]), strict=True)]
        scores = {k: (0.0, "") for k in features}
        if len(group) >= 4:
            for i, channel in enumerate(names):
                for f, label in _FEATURES.items():
                    center = median(v[i][f] for v in features.values())
                    diffs = {k: abs(v[i][f] - center) for k, v in features.items()}
                    scale = median(diffs.values()) or max(diffs.values()) or 1
                    for k, v in diffs.items():
                        # Only ranks within this group are meaningful. Bound extreme ratios.
                        scores[k] = max(scores[k], (min(v/scale, 1e12), f"{channel} 的{label}"))
        ordered = sorted(group, key=lambda r: (scores[r["record_id"]][0], r["record_id"]))
        # Alternate far and near representatives. Never identify the median as a healthy window.
        contrast = scores[ordered[-1]["record_id"]][0] > scores[ordered[0]["record_id"]][0]
        left, right = 0, len(ordered)-1
        while left <= right:
            high = contrast and (len(ordered)-1-right == left)
            row = ordered[right if high else left]
            right -= int(high)
            left += int(not high)
            k = row["record_id"]
            ref = next((r["record_id"] for r in ordered if r["record_id"] != k), None)
            if len(group) < 4:
                pick, reason = "insufficient", "同设备同工况不足四窗，仅供核对采集和工况记录。"
                ref = None
            elif high:
                pick, reason = "contrast", f"{scores[k][1]}与同组中位数差异较大，请核对波形和运行记录。"
            else:
                pick, reason = "coverage", "补充同设备同工况的对照，避免只复核差异大的窗口。"
            meta = {field: row[field] for field in ("record_id", "physical_id", "environment_id",
                                                     "session_id", "source_sha256", "start_utc", "end_utc")}
            yield key, dict(**meta, selection=pick, reason=reason, peer_count=len(group),
                            features=features[k], values=values[k],
                            reference=dict(record_id=ref, values=values[ref]) if ref else None)


def _pathways(catalog, profile, input_sha256):
    """Align audit features to the structural vocabulary, without assuming a fault target."""
    aid = []
    for tag, features, caveat in (
        ("level", ["mean"], "均值不保留采样顺序。"),
        ("dispersion", ["std"], "标准差不定位幅值变化发生的时刻。"),
        ("extrema", ["peak_to_peak"], "峰峰值不能区分单次冲击和反复变化。"),
        ("local_order", ["mean_abs_step"], "相邻差的绝对值均值丢失符号和具体时刻。"),
    ):
        applicable = [c["channel"] for c in profile["channels"] if c["min"] != c["max"]
                      and (tag != "local_order" or c["constant_windows"] < profile["records"])]
        candidates = [item["id"] for item in catalog["items"] if tag in item["provides"]]
        aid.append(dict(information=tag, measured_by=features, limitation=caveat,
                        channels_with_variation=applicable, candidate_components=candidates))
    return dict(schema="phm.autogen.wave-information.v1", goal="human_review",
                input_sha256=input_sha256, components_sha256=catalog["components_sha256"],
                evidence="OBSERVED_VALUES_AND_STRUCTURAL_ALTERNATIVES", mappings=aid,
                additional_measurements=[dict(feature="rms", interpretation="幅值平方均值的平方根，含偏置。")],
                fault_labels_used=False, diagnostic_utility="UNKNOWN",
                note="备选组件按计算机制列出，未拟合。实测描述量与备选组件的输出不保证相等。")


def explore(data, obs, folder, *, limit=12, components=None):
    """Read only UNLABELED. Never require a fault taxonomy, model or labeled reference set."""
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("WAVE_QUEUE_LIMIT: 复核数应在 1 至 64 之间")
    catalog = capabilities(default_components() if components is None else components)
    rows, values, audit = load_unlabeled(data, obs, folder)
    spec = data["input"]
    channels = [dict(name=c["name"], unit=c["unit"]) for c in spec["channels"]]
    size = spec["window_samples"] * len(channels)
    # Two windows per card including the reference. The JSON interchange has a 16 MiB cap.
    capacity = min(limit, 100_000 // size)
    if not capacity:
        raise ValueError("WAVE_QUEUE_SIZE: 单窗超过复核页面的 100000 数值上限，请选择较短窗口或较少通道")
    groups = defaultdict(list)
    for key, entry in _groups(rows, values, [c["name"] for c in channels]):
        if len(groups[key]) < capacity:
            groups[key].append(entry)
    queue = []
    for i in range(capacity):
        for group in groups.values():
            if i < len(group):
                queue.append(group[i])
                if len(queue) == capacity:
                    break
        if len(queue) == capacity or len(queue) == len(rows):
            break

    measured = profile({"data": data}, rows, values, role="UNLABELED")
    issues = assess_unlabeled(data, obs)
    def warn(code, detail, action):
        issues.append(dict(code=code, severity="WARN", path="/raw", detail=detail, action=action))

    if audit["arrival_scope"] == "unknown":
        warn("UNKNOWN_ARRIVAL", "文件中仅能验证采样时刻，在线到达时间未知。", "在线部署前另采到达时刻和质量码。")
    if len(groups) > capacity:
        warn("PARTIAL_COVERAGE", "复核名额少于设备与工况组合数，部分组未抽取。",
             "增加名额或分批次查看未覆盖的组。")
    if measured["devices"] < 2:
        warn("ONE_DEVICE", "只有一台设备，不能评价跨设备泛化。", "后续独立采集其他设备，勿将会话冒充设备。")
    if any(c["constant_windows"] for c in measured["channels"]):
        warn("FLAT_CHANNELS", "存在整窗恒定的通道。", "核对停机记录、测点量程和采集链路。")
    recipe = dict(schema="phm.autogen.review-sampling.v1", goal="human_review",
                  scope="UNLABELED_ONLY", groups=["physical_id", "environment_id"],
                  min_group_size=4, features=list(_FEATURES),
                  rank="max_abs_deviation_from_group_median_over_mad",
                  zero_mad="max_abs_deviation_or_one", ratio_cap=1e12,
                  choose="round_robin_by_group_alternating_far_and_near", requested=limit,
                  groups_total=len(groups), groups_sampled=min(len(groups), capacity),
                  automatic_labels=False, healthy_reference=False)
    review = dict(schema="phm.autogen.wave-review.v1", origin=data["data"]["origin"],
                  input_sha256=digest([data, obs, audit]), records=len(rows),
                  devices=measured["devices"], environments=measured["environments"],
                  sampling_hz=spec["channels"][0]["sampling_hz"], window_samples=spec["window_samples"],
                  channels=channels, arrival_scope=audit["arrival_scope"], issues=issues, queue=queue,
                  sampling=recipe, production_approved=False, supervised_training_ready=False)
    review["review_sha256"] = digest(review)
    return {"review.json": review, "annotations.json": blank_annotations(review),
            "information.json": _pathways(catalog, measured, review["input_sha256"]),
            "capabilities.json": catalog,
            "profile.json": measured, "intake.json": audit}


def pretrain(case):
    """Evaluate the optional offline encoder against simple methods on identical masks."""
    from .reconstruct import reconstruct
    case = Path(case)
    data, obs = read_wave_case(case)
    components = load_file(case / "cards/components.json")
    strategy = load_file(case / "cards/strategy.json")
    rows, values, audit = load_unlabeled(data, obs, case / "raw")
    experiment = reconstruct(data, components, strategy, rows, values)
    report = experiment["report"]
    report.update(input_sha256=digest([data, obs, audit]),
                  supervised_training_ready=False, deployment_timing_verified=False)
    report["report_sha256"] = digest(report)
    return {"encoder.json": experiment["snapshot"], "reconstruction.json": report, "intake.json": audit}
