"""Resolve task, evidence, cost, and module interfaces before any estimator is fit."""
from __future__ import annotations

from collections import defaultdict

from ..industrial.telemetry import require
from ..industrial_contracts.contracts import _fingerprint
from ..industrial_contracts.design_engine import MAX_SOURCE_FITS
from .sequence import components
from .tabular import table_plan


def issue(path, code, hint):
    return {"path": path, "code": code, "hint": hint}


def capabilities(contract):
    """Describe execution boundaries separately from input validity."""
    inputs, task = contract["input"], contract["task"]
    seq = inputs["layout"] == "sequence"
    binary = seq and task["kind"] == "classification" and len(task["labels"]) == 2
    if seq:
        rates = {c["sampling_hz"] for c in inputs["channels"]}
        if len(rates) != 1 or min(rates) < 1e-6:
            yield issue("/input/channels", "SYNC_REQUIRED", "现有波形读取器要求同频同步，采样率至少 1e-6 Hz")
        if binary and inputs["window_samples"] > 4096:
            yield issue("/input/window_samples", "NEURAL_WINDOW_LIMIT", "波形分类后端仅支持 2 至 4096 点")
    if task["kind"] in {"remaining_life", "forecasting"}:
        yield issue("/task/kind", "NO_ESTIMATOR", "可登记并核对样本，尚未接入此目标的估计器和验证协议")
    elif seq and not (binary or task["kind"] == "anomaly_detection"):
        yield issue("/task/kind", "NO_SEQUENCE_HEAD", "时序暂支持二分类与健康态异常检测")
    elif not seq and task["kind"] not in {"classification", "regression"}:
        yield issue("/task/kind", "NO_TABLE_HEAD", "数值表格暂支持分类与回归")
    if contract["data"]["split"] != "physical_group":
        yield issue("/data/split", "NO_FORWARD_SEARCH", "尚无前向分块搜索，请保留真实的时间验证目标")
    if contract["lifecycle"]["mode"] == "update" and not (binary and "monitor" in contract):
        yield issue("/lifecycle/mode", "NO_UPDATE", "增量版本目前只支持启用健康监测的时序二分类")


def _reference(rows, normal):
    by_context = defaultdict(list)
    for r in rows:
        by_context[r["environment_id"]].append(r)
    for env, group in sorted(by_context.items()):
        good = [r for r in group if r["label"] == normal]
        devices = len({r["physical_id"] for r in good})
        yield dict(environment_id=env, healthy_devices=devices, healthy_windows=len(good),
                   eligible=devices >= 2 and len(good) >= 3)


def _transfer(plan, ctx, parent):
    from ..industrial.neural_search import check_fit_budget, prepare_data
    from ..industrial.neural_transfer import _FITS_PER_SPLIT, _ORDER

    rows = ctx.train
    _, y, groups = prepare_data(rows, ctx.values, ctx.cards["trial"])
    devices = set(groups)
    require(len(set(zip(groups, y))) == 2 * len(devices), "TRANSFER_DEVICE_BOTH_CLASSES_REQUIRED")
    strategies, fits = _ORDER, _FITS_PER_SPLIT
    if ctx.auxiliary is not None:
        from ..industrial.adaptation import STRATEGIES, _FITS, estimate_pretraining

        strategies, fits = STRATEGIES, sum(_FITS.values())
        plan["unlabeled_sha256"] = _fingerprint(ctx.auxiliary)
        plan["unlabeled_windows"] = len(ctx.auxiliary)
    calls = fits * (len(devices) + 1 if len(devices) > 1 else 1)
    require(calls <= MAX_SOURCE_FITS, "TRANSFER_FIT_BUDGET")
    plan.update(engine="waveform_transfer", strategies=list(strategies),
                planned_fit_calls=calls, architecture="inherit_active",
                selection="leave_one_new_device_out" if len(devices) > 1 else "single_device_preset")
    if parent is None:
        return
    spec = parent["selected_spec"]
    if ctx.auxiliary is not None:
        require(spec["family"] != "linear" and spec["samples"] >= 4, "ADAPTATION_ENCODER_REQUIRED")
        plan["pretraining_tensor_bytes"] = estimate_pretraining(
            ctx.cards["trial"], spec, len(ctx.auxiliary), components(spec)["head_input"])
    if parent["routed"]:
        require(len({r["environment_id"] for r in rows}) == 1, "ADAPTATION_SINGLE_ENVIRONMENT")
    plan.update(parent_spec=spec, components=components(spec),
                pooled_tensor_bytes=check_fit_budget(
                    spec, len(rows) + parent["records"], ctx.cards["trial"]))


def plan_for(ctx, warnings, parent=None):
    c, rows, values = ctx.contract, ctx.train, ctx.values
    inp, task = c["input"], c["task"]
    devices = sorted({r["physical_id"] for r in rows})
    names = [s["name"] for s in inp["channels"]]
    plan = dict(channels=names, target=task["target"], task=task["kind"],
                metric=c["objective"]["metric"], budget=c["budget"], split=c["data"]["split"],
                train_sha256=_fingerprint(rows), devices=devices, train_records=len(rows))
    if inp["layout"] == "tabular":
        specs = table_plan(c, rows, values)
        plan.update(engine="numeric_table", candidates=specs, selection="leave_one_device_out",
                    planned_fit_calls=len(specs) * len(devices) + 1)
        return plan
    plan["input_shape"] = ["B", inp["window_samples"], len(names)]
    if "monitor" in c:
        plan["statistics"] = ctx.cards["monitor"]["statistics"]
    if c["lifecycle"]["mode"] == "update":
        _transfer(plan, ctx, parent)
        return plan
    refs = []
    if "monitor" in c:
        refs = list(_reference(rows, task["healthy_label"]))
        plan["health_reference"] = refs
    missing = [r["environment_id"] for r in refs if not r["eligible"]]
    if task["kind"] == "anomaly_detection":
        require(not missing, "ANOMALY_NEEDS_HEALTHY_REFERENCE")
        require(len(refs) <= MAX_SOURCE_FITS, "TOO_MANY_MODEL_PARTITIONS")
        plan.update(engine="healthy_only", selection="preset_per_environment",
                    candidates=[dict(family="isolation_forest", health_score="peak_z")],
                    planned_fit_calls=len(refs))
        return plan
    if missing:
        warnings.append(issue("/train.csv", "HEALTH_REFERENCE_MISSING",
                              "以下工况缺少跨两台设备、至少三个健康窗口的参考 " + ", ".join(missing)))
    from ..industrial.neural_search import plan_network

    study = plan_network(rows, values, ctx.cards["trial"], ctx.config)
    specs = study["specs"]
    zero = ctx.cards["trial"]["healthy_label"]
    plan.update(health_monitor="monitor" in c, engine="waveform_binary", selection="leave_one_device_out",
                config=ctx.config, excluded=study["excluded"],
                planned_fit_calls=len(devices) * len(specs) + 1,
                candidates=[dict(spec=s, components=components(s),
                                 estimated_tensor_bytes=study["estimates"][s["id"]]) for s in specs],
                output_labels=[zero, next(k for k in task["labels"] if k != zero)])
    for family in ctx.cards["trial"]["candidate_families"]:
        if not any(s["family"] == family for s in specs):
            warnings.append(issue("/search/encoders", "UNTRIED_FAMILY",
                                  f"{family} 未进入候选，请检查卷积核、窗口、参数和拟合次数预算"))
    return plan
