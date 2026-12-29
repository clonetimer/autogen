"""Render offline model update decisions, preserving the order of the supplied receipts."""
from __future__ import annotations

import argparse
from html import escape
import json
from math import isfinite
from pathlib import Path
import re

STATUS = {"INACTIVE": "已停用或评审已过期", "ACTIVE": "已启用", "PENDING": "通过，待启用", "REJECTED": "未通过"}
ENDPOINTS = {"model": "故障诊断", "single_window_health": "单窗健康评估"}
METHODS = {"peak_z": "最大标准化偏离", "knn": "第 3 近邻距离"}
STRATEGIES = {"source_only": "沿用原模型", "scratch": "目标设备从零训练",
              "frozen": "冻结编码器，仅训练分类头", "finetune": "全网微调",
              "pooled": "合并源和目标数据重训"}
ADAPTATION_STRATEGIES = {
    **STRATEGIES, "aligned": "仅校正通道", "aligned_frozen": "校正通道后训练分类头",
    "scratch_long": "目标设备从零训练（加长）",
    "ssl_frozen": "自监督预训练后训练分类头", "aligned_ssl": "校正通道、自监督预训练后训练分类头",
}
ADAPTATION_SCHEMA = "phm.autogen.adaptation.v1"
REASONS = {
    "BOTH_LABELS_REQUIRED": "缺少正常或故障样本",
    "INCOMPLETE_COVERAGE": "候选未覆盖全部记录",
    "LOW_RECALL": "召回率低于下限",
    "HIGH_FALSE_ALARM": "误报率超过上限",
    "RECALL_REGRESSION": "召回率下降过多",
    "FALSE_ALARM_REGRESSION": "误报率上升过多",
    "PARTIAL_INCUMBENT_COVERAGE": "旧版只覆盖组内部分记录，无法配对比较",
    "MISSING_VALIDATION_CONTEXT": "缺少该工况独立验证",
    "MISSING_TARGET_VALIDATION": "目标工况缺少独立验证数据",
    "INSUFFICIENT_VALIDATION_DEVICES": "该工况验证设备数不足",
    "INSUFFICIENT_DEVICES": "验证设备数不足",
    "INCOMPLETE_FOLD_COVERAGE": "部分训练组无法留出比较",
    "HEALTH_DESIGN_FIT_LIMIT": "训练组比较超出拟合预算",
    "REQUIRES_PHYSICAL_DEVICE_HOLDOUT": "当前划分不支持按设备留出比较",
    "REQUIRES_BINARY_CLASSIFICATION": "当前任务不支持二分类留组比较",
}

CSS = """
*{box-sizing:border-box}body{margin:0;background:#eff4f6;color:#173141;
font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1160px;margin:auto;padding:26px}header,article{border-radius:10px;padding:22px 26px}
header{background:#123148;color:white;border-top:5px solid #28b9aa}header p,header small{color:#c2e6e7}
header small,.index{letter-spacing:.08em}article{margin:18px 0;background:white;border:1px solid #dbe6ea}
h1,h2,h3,p{margin:0}h1{font-size:27px}h2{font-size:21px}h3{font-size:17px;margin-top:18px}
p,footer{color:#4b6270;margin:6px 0;font-size:14px}article,td{overflow-wrap:anywhere}
.status{font-weight:700;color:#096d5f}.PENDING{color:#83530b}.REJECTED{color:#a43721}
.index{font-size:13px;color:#607885}.issue{padding:9px 14px;background:#fff1e9;color:#8d2c15}
code{font-size:.92em}.scroll{overflow:auto;margin:10px 0}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:7px 10px;border-bottom:1px solid #e2eaee;text-align:left}th{background:#edf4f6;white-space:nowrap}
tr:nth-child(even){background:#f7fafb}.new{font-weight:650;color:#16465b}
summary{color:#12596d;font-weight:650;cursor:pointer}details{margin-top:12px;border-top:1px solid #e1eaee;padding-top:10px}
@media(max-width:700px){main{padding:8px}article,header{padding:14px}h1{font-size:22px}}
@media print{body{background:white}main{padding:0}article{break-before:page;border:0;padding:8px}
header,header p,header small{background:white;color:#123148}.scroll{overflow:visible}
th,td{padding:4px;font-size:10px}tr,h2,h3{break-inside:avoid}h2,h3{break-after:avoid}}
"""


def _count(n):
    if type(n) is not int or n < 0:
        raise ValueError("Invalid count")
    return n


def _rate(v):
    if v is None:
        return "—"
    if type(v) not in (int, float) or not 0 <= v <= 1:
        raise ValueError("Invalid fraction")
    return f"{v:.1%}"


def _short(digest):
    if digest is None:
        return "无"
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Invalid version digest")
    return f'<code title="{digest}">{digest[:12]}</code>'


def _table(headers, rows):
    """Cells are already escaped or built from static markup and validated numbers."""
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{s}</td>" for s in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _reason(reason):
    parts = reason.split("/")
    label = REASONS.get(parts[-1])
    if not label:
        return escape(reason)
    labels = {"aggregate": "总体", **ENDPOINTS}
    if "transfer" in parts:
        labels.update(target="目标工况合计", transfer="迁移对照", **ADAPTATION_STRATEGIES)
    sections = [labels.get(p, p) for p in parts[:-1]]
    return escape(" · ".join([*sections, label]))


def _scores(row):
    tp, fp = _count(row["tp"]), _count(row["fp"])
    faults, normal = tp + _count(row["fn"]), fp + _count(row["tn"])
    coverage = _rate(row["coverage"])
    if not faults + normal:
        coverage = "未覆盖"
    return [f'{coverage}（{faults + normal}/{_count(row["records"])}）',
            f'{_rate(row["fault_recall_on_scored"])}（{tp}/{faults}）' if faults else "—",
            f'{_rate(row["false_alarm_fraction_on_scored"])}（{fp}/{normal}）' if normal else "—"]


def _compare(old, new, label):
    for key, name in ENDPOINTS.items():
        if old is not None:
            yield [label, name, "旧版", *_scores(old[key])]
        yield [label, name, '<span class="new">候选</span>', *_scores(new[key])]


def _by_group(report):
    groups = {(g["physical_id"], g["environment_id"]): g for g in report["groups"]}
    if not groups or len(groups) != len(report["groups"]):
        raise ValueError("Missing or duplicate validation group")
    return groups


def _validation(r):
    old = r["incumbent"]
    new = r["candidate"]
    prev = _by_group(old) if old is not None else {}
    curr = _by_group(new)
    if prev and prev.keys() != curr.keys():
        raise ValueError("Unpaired comparison groups")
    devices = len({k[0] for k in curr})
    headers = ["范围", "评估路径", "版本", "覆盖率", "故障召回率", "正常误报率"]
    all_rows = _compare(old["aggregate"] if old is not None else None, new["aggregate"], "总体")
    grouped, extended = [], []
    for key in sorted(curr, key=lambda k: (k[1], k[0])):
        label = escape(key[0]) + "<br>" + escape(key[1])
        grouped.extend(_compare(prev.get(key), curr[key], label))
        if prev and any(prev[key][k]["coverage"] == 0 and curr[key][k]["coverage"] == 1
                        for k in ENDPOINTS):
            extended.append(key[1])
    extra = ""
    if extended:
        environments = "、".join(escape(x) for x in sorted(set(extended)))
        extra = (f'<p class="status">新增覆盖 · {environments} 中有 {len(extended)} 组至少一条评估路径'
                 '从旧版未覆盖变为候选完整覆盖。</p>')
    return (f'<h3>留出验证 · {devices} 台设备，{len(curr)} 个设备与工况组合</h3>'
            '<p>覆盖率按全部验证记录计算。召回率和误报率只统计已作答的故障和正常记录。'
            '横线表示没有可计算的分母。新旧覆盖范围不同时，只对共同完整作答的组比较退步幅度。</p>'
            f'{extra}{_table(headers, all_rows)}<details><summary>按设备和工况核对 {len(curr)} 组结果</summary>'
            f'{_table(["设备 / 工况", *headers[1:]], grouped)}</details>')


def _changes(gate):
    lines = []
    for key, name in ENDPOINTS.items():
        delta = gate.get("aggregate", {}).get(key, {}).get("delta")
        if delta is not None:
            recall, alarm = delta["recall"], delta["false_alarm"]
            if any(type(v) not in (int, float) or not -1 <= v <= 1 for v in (recall, alarm)):
                raise ValueError("Invalid comparison")
            lines.append(f'{name}的 {_count(delta["records"])} 条可比记录中，'
                         f'召回率变化 {recall*100:+.2f} 个百分点，误报率变化 {alarm*100:+.2f} 个百分点。')
    return f'<p>{"".join(lines)}</p>' if lines else ""


def _diagnostic_choices(diagnosis):
    rows = []
    for m in diagnosis:
        if m.get("selection_objective") != "MAXIMIN_RECALL_SPECIFICITY":
            continue
        candidates = {c["pipeline_id"]: c for c in m["candidates"]}
        for rank, key in enumerate(m["shortlist"], 1):
            c = candidates[key]
            rows.append([rank, escape(key), escape(c["algorithm_family"]), escape(c["preprocessing"]),
                         _rate(c["source_worst_group_recall"]), _rate(c["source_worst_group_specificity"]),
                         _rate(c["source_macro_balanced_accuracy"])])
    if not rows:
        return ""
    return (f'<details><summary>查看 {len(rows)} 条诊断流程的训练排名</summary>'
            '<p>仅用训练设备轮流留出，优先提高最差组召回率与特异度中较低的一项。'
            '特异度表示已正确判为正常的健康记录比例。</p>'
            + _table(["名次", "流程", "诊断模型", "预处理", "最差组召回率", "最差组特异度", "宏平均平衡准确率"], rows)
            + '</details>')


def _selection(label, chosen):
    return f'<span class="new">{label} · 入选</span>' if chosen else label


def _fold_scores(row):
    return [_rate(row["worst_endpoint"]), _rate(row["macro_balanced_accuracy"])]


def _paired_scores(metrics):
    faults, normal = _count(metrics["faults"]), _count(metrics["healthy"])
    tp, fp = _count(metrics["tp"]), _count(metrics["fp"])
    if tp + _count(metrics["fn"]) != faults or fp + _count(metrics["tn"]) != normal:
        raise ValueError("Inconsistent transfer counts")
    return [f'{_rate(metrics["recall"])}（{tp}/{faults}）' if faults else "—",
            f'{_rate(metrics["false_alarm"])}（{fp}/{normal}）' if normal else "—",
            _rate(metrics["balanced_accuracy"])]


def _points(delta):
    if delta is None:
        return "—"
    if type(delta) not in (int, float) or not -1 <= delta <= 1:
        raise ValueError("Invalid paired difference")
    return f"{delta * 100:+.1f}"


def _transfer_audit(r, study, candidates):
    audit, selected = r["transfer_audit"], study["selected_strategy"]
    adaptation = study.get("schema") == ADAPTATION_SCHEMA
    strategies = ADAPTATION_STRATEGIES if adaptation else STRATEGIES
    references = ("source_only", "scratch", "aligned") if adaptation else ("source_only", "scratch")
    count = "十" if adaptation else "五"
    if (audit["selected_strategy"] != selected
            or audit["held_sha256"] != r["candidate"]["held_sha256"]
            or audit["max_regression"] != r["policy"]["max_regression"]
            or audit["passed"] is not (not audit["reasons"])
            or not set(audit["reasons"]) <= set(r["gate"]["reasons"])
            or set(audit["controls"]) != set(strategies)
            or (adaptation and audit["target_environments"] != [study["unlabeled"]["environment_id"]])
            or set(audit["comparisons"]) != set(references)):
        raise ValueError("Inconsistent transfer evidence")
    controls = audit["controls"]
    population = controls[selected]["target"]
    rows = []
    for key, label in strategies.items():
        metrics = controls[key]["target"]
        if (controls[key]["artifact_sha256"] != candidates[key]["artifact_sha256"]
                or any(metrics[k] != population[k] for k in ("faults", "healthy"))):
            raise ValueError("Unpaired transfer controls")
        rows.append([_selection(label, key == selected), *_paired_scores(metrics)])
    differences = []
    tied = True
    for key in references:
        change = audit["comparisons"][key]
        tied &= change["recall_delta"] == change["false_alarm_delta"] == 0
        differences.append([strategies[key], _points(change["recall_delta"]),
                            _points(change["false_alarm_delta"]), _points(change["balanced_accuracy_delta"])])
    modes = "、".join(escape(m) for m in audit["target_environments"])
    routing = ("目标以外的工况沿用原诊断器，健康评分按版本单独验收。"
               if audit.get("routing") == "TARGET_ENVIRONMENT_ONLY" else "")
    verdict = ('<p class="status">迁移对照通过，逐组及合计均未超出允许退步范围。</p>'
               if audit["passed"] else '<p class="issue">迁移对照未通过，具体原因见本轮评估结果。</p>')
    if tied:
        baseline_count = "三" if adaptation else "两"
        verdict += f'<p>入选策略与{baseline_count}项对照的合计召回率和误报率相同，本次验证未显示性能增益。</p>'
    return (f'<h3>独立验证 · 目标工况{count}种策略配对比较</h3>'
            f'<p>目标工况取新增训练设备出现过的工况（{modes}），可与旧工况重叠。'
            f'{count}种分类器使用相同的独立验证窗口，即使缺少健康参考也单独比较诊断结果。'
            f'这些结果不改变监测覆盖率或已选策略。{routing}</p>'
            + _table(["策略", "故障召回率", "正常误报率", "平衡准确率"], rows)
            + '<p>下表为入选策略减去对照的合计差值，单位为百分点。召回率越高越好，误报率越低越好。'
            '验收分别检查每个设备与工况组合及合计的召回率和误报率。</p>'
            + _table(["对照", "召回率变化", "误报率变化", "平衡准确率变化"], differences)
            + verdict)


def _number(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("Invalid adaptation measurement")
    return f"{value:.5g}"


def _adaptation(study, candidates, columns):
    data, alignment = study["unlabeled"], study["alignment"]
    devices, samples = data["devices"], _count(data["windows"])
    counts = alignment["device_counts"]
    if (not devices or sorted(counts) != sorted(devices) or counts != data["device_counts"]
            or sum(_count(n) for n in counts.values()) != samples
            or any(n < 2 for n in counts.values()) or alignment["windows"] != samples
            or alignment["artifact_sha256"] != candidates["aligned"]["artifact_sha256"]
            or alignment["parent_artifact_sha256"] != candidates["source_only"]["artifact_sha256"]
            or len(alignment["channels"]) != study["selected_spec"]["channels"]):
        raise ValueError("Inconsistent channel alignment")
    corrections = [[_count(c["index"]) + 1, _number(c["source_center"]), _number(c["source_scale"]),
                    _number(c["target_center"]), _number(c["target_scale"]),
                    _number(c["gain"]), _number(c["offset"])] for c in alignment["channels"]]

    traces = []
    for key, parent in (("ssl_frozen", "source_only"), ("aligned_ssl", "aligned")):
        fit, candidate = study["pretraining"][key], candidates[key]
        if (fit["windows"] != samples or fit["objective"] != "MASKED_AUTOCORRELATION"
                or fit["steps"] != candidate["pretraining_steps"]
                or fit["trainable_parameters"] != candidate["pretraining_parameters"]
                or fit["parent_artifact_sha256"] != candidates[parent]["artifact_sha256"]):
            raise ValueError("Inconsistent pretraining evidence")
        traces.append([ADAPTATION_STRATEGIES[key], _count(fit["mask_samples"]),
                       "、".join(str(_count(n)) for n in fit["lags"]),
                       _number(fit["initial_loss"]), _number(fit["final_loss"])])

    rows = []
    for key in study["tie_break_order"]:
        item = candidates[key]
        label = _selection(ADAPTATION_STRATEGIES[key], key == study["selected_strategy"])
        pre, sup = _count(item["pretraining_steps"]), _count(item["supervised_steps"])
        aligned = _count(item["alignment_fits"])
        if (_count(item["steps"]) != pre + sup or aligned != int(key.startswith("aligned"))
                or bool(pre) != (key in study["pretraining"])):
            raise ValueError("Invalid adaptation budget")
        rows.append([label, "是" if aligned else "否", f"{pre} / {sup}",
                     f'{_count(item["pretraining_parameters"])} / {_count(item["trainable_parameters"])}',
                     *_fold_scores(item)])
    return (f'<h3>新设备无标签数据 · {escape(data["environment_id"])}</h3>'
            f'<p>{len(devices)} 台新增设备另提供 {samples} 个无标签窗，用于通道校正与自监督预训练。'
            '通道校正让每台设备权重相同。自监督预训练遮挡连续片段，预测完整波形的自相关。'
            '表中步数和参数量按预训练、监督训练分列，步数相同也可能有不同的计算成本。</p>'
            + _table(["策略", "通道校正", "步数（预 / 监督）", "参数量（预 / 监督）", *columns], rows)
            + '<details><summary>核对全量训练的校正系数与预训练损失</summary>'
            '<p>按输入顺序列出通道。将目标读数乘以增益再加上偏移，等价于映射到源模型的输入尺度。</p>'
            + _table(["通道", "源均值", "源标准差", "目标均值", "目标标准差", "增益", "偏移"], corrections)
            + '<p>两次损失使用相同遮挡进行计算。损失下降不能证明故障诊断改善，预训练投影头也不参与推断。</p>'
            + _table(["策略", "遮挡点数", "滞后点数", "初始损失", "结束损失"], traces)
            + '</details>')


def _fusion(spec):
    return " · 时频融合（相对频带能量）" if spec.get("fusion") == "bandpower" else ""


def _waveform(r):
    if "neural" not in r:
        return ""
    study = r["neural"]["study"]
    spec = study["selected_spec"]
    title = (f'<p>入选结构 <code>{escape(spec["id"])}</code>{_fusion(spec)}，每窗 {_count(spec["samples"])} 个采样点，'
             f'{_count(spec["channels"])} 个通道，共 {_count(spec["parameters"])} 个参数。</p>')
    columns = ["最差单项", "设备平均平衡准确率"]
    objective = "先比较所有留出设备的召回率与特异度中的最低值，再比较各设备的平均平衡准确率。"
    if "selected_strategy" not in study:
        rows = []
        for c in study["candidates"]:
            item = c["spec"]
            rows.append([_selection(escape(item["family"]) + _fusion(item), spec == item),
                         _count(item["width"]) or "—", _count(item["kernel"]) or "—",
                         _count(item["parameters"]), *_fold_scores(c)])
        return ('<h3>结构搜索 · 仅用训练设备</h3>' + title
                + f'<p>每次留出一台设备，其余设备用于训练。{objective}同分时优先选择参数更少的结构。</p>'
                + _table(["模型", "宽度", "卷积核长度", "可训练参数", *columns], rows))
    chosen = study["selected_strategy"]
    candidates = {c["strategy"]: c for c in study["candidates"]}
    order = study["tie_break_order"]
    adaptation = study.get("schema") == ADAPTATION_SCHEMA
    strategies = ADAPTATION_STRATEGIES if adaptation else STRATEGIES
    if (len(candidates) != len(study["candidates"]) or set(candidates) != set(strategies)
            or len(order) != len(strategies) or set(order) != set(strategies) or chosen not in candidates
            or candidates[chosen]["artifact_sha256"] != r["neural"]["model"]["artifact_sha256"]):
        raise ValueError("Inconsistent transfer study")
    if study["selection_method"] == "PRESET_SINGLE_DEVICE_NO_RANKING":
        preset = "仅校正通道" if adaptation else "冻结编码器"
        if adaptation and (chosen != "aligned" or len(study["unlabeled"]["devices"]) != 1):
            raise ValueError("Invalid single-device adaptation")
        note = f"仅新增一台训练设备，无法跨设备留出比较。按预设{preset}，表中横线表示未排名。"
    elif study["selection_method"] == "LEAVE_ONE_NEW_DEVICE_OUT":
        note = f"每次留出一台新增训练设备。{objective}同分时按表中顺序优先选择。"
        if adaptation:
            note += "每折的校正和预训练均排除留出设备的全部无标签窗。"
    else:
        raise ValueError("Unknown transfer selection method")
    if not study["learned_encoder"]:
        note += "该线性模型使用固定统计量，编码器没有可学习参数。"
    if adaptation:
        training = _adaptation(study, candidates, columns)
    else:
        rows = [[_selection(STRATEGIES[k], k == chosen), _count(candidates[k]["steps"]),
                 _count(candidates[k]["trainable_parameters"]), *_fold_scores(candidates[k])] for k in order]
        training = _table(["策略", "步数", "可训练参数", *columns], rows)
    return ('<h3>跨设备迁移 · 训练阶段选定策略</h3>' + title
            + f'<p>源设备 {_count(study["source_windows"])} 窗，新增设备 {_count(study["target_windows"])} 窗。'
              f'{note}步数和可训练参数仅计本轮每次拟合。</p>'
            + training
            + _transfer_audit(r, study, candidates))


def _design(r):
    health, train = r["health_design"], r["training"]
    models = []
    for m in r["diagnosis"]:
        p = m["selected_pipeline"]
        context = " / ".join(str(c) for c in m["context"] if c is not None) if m["context"] else ""
        models.append([escape(context) or "全局", escape(p["algorithm_family"] if p else m["status"]),
                       escape(p["preprocessing"]) if p else "—",
                       escape("、".join(p["input_channels"])) if p else "—", _count(m["actual_fit_calls"])])
    method = METHODS[health["method"]]
    if health["status"] == "RANKED":
        note = f"按训练设备留组比较选用{method}。下表中的 AUC 衡量训练组内区分能力，仅用于选型。"
        rows = [[METHODS[x["method"]], _rate(x["worst_group_auc"]), _rate(x["macro_auc"]),
                 _count(x["actual_fit_calls"])] for x in health["candidates"]]
        ranking = _table(["健康评分", "最差组 AUC", "组平均 AUC", "拟合次数"], rows)
    elif health["status"] == "PRESET":
        note = f'预设{method}，未排名。{_reason(health["reason"] or "")}'
        ranking = ""
    else:
        raise ValueError("Unknown design status")
    return (f'<h3>训练与选型 · {_count(train["devices"])} 台训练设备</h3>'
            f'<p>训练记录 {_count(train["records"])} 条，独立校准记录 {_count(train["calibration_records"])} 条。'
            f'健康评分采用{method}。</p>'
            f'{_table(["适用范围", "诊断模型", "预处理", "输入通道", "拟合次数"], models)}'
            f'{_diagnostic_choices(r["diagnosis"])}'
            f'<details><summary>查看健康评分选型依据</summary><p>{note}</p>{ranking}</details>'
            f'{_waveform(r)}')


def _section(number, r):
    gate, policy = r["gate"], r["policy"]
    state = r["decision"]
    if (r["schema"] != "phm.autogen.industrial-update.v1" or state not in STATUS
            or gate["passed"] is not (state != "REJECTED") or r["version"] is None):
        raise ValueError("Inconsistent update decision")
    selected = _short(r["version"])
    reasons = "".join(f'<div class="issue">{_reason(x)}</div>' for x in gate["reasons"])
    devices = "、".join(escape(x) for x in r["new_devices"]) or "无"
    return (f'<article><span class="index">评估 {number:02d}　·　候选 {selected}</span>'
            f'<h2 class="status {state}">{STATUS[state]}</h2>'
            f'<p>原版本 {_short(r["parent"])}　→　评估结束时启用版本 {_short(r["active"])}</p>'
            f'<p>新增训练设备 {devices}</p>{reasons}'
            f'<p>验证至少 {_count(policy["min_devices"])} 台设备，各组要求完整覆盖且含正常与故障记录。'
            f'召回率 ≥ {_rate(policy["min_recall"])}，误报率 ≤ {_rate(policy["max_false_alarm"])}，'
            f'允许退步上限 {_rate(policy["max_regression"])}（绝对差）。</p>'
            f'{_validation(r)}{_changes(gate)}{_design(r)}</article>')


def render(reports):
    """Render one or more independent receipts. Never infer live state from their order."""
    if not reports:
        raise ValueError("Expected one or more update reports")
    sections = "".join(_section(i, r) for i, r in enumerate(reports, 1))
    timeline = [[f"{i:02d}", _short(r["version"]), STATUS[r["decision"]], _short(r["active"]),
                 _count(r["training"]["devices"]), len(r["candidate"]["groups"])]
                for i, r in enumerate(reports, 1)]
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'">'
            f'<title>模型更新评估</title><style>{CSS}</style><body><main>'
            '<header><small>PHM AutoDesign　/　工业设备离线研究</small><h1>模型更新评估</h1>'
            '<p>按输入报告顺序展示每轮验收记录。版本状态仅反映当次评估结束时的结果。</p></header>'
            f'{_table(["序号", "候选版本", "决策", "当轮启用版本", "训练设备数", "验证组数"], timeline)}'
            f'{sections}<footer>版本号显示摘要前 12 位。仅供离线复核，未评估连续告警或现场控制适用性。</footer>'
            '</main></body></html>')


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        reports = [json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=_unique) for p in args.input]
        page = render(reports)
        with args.output.open("x", encoding="utf-8", newline="\n") as target:
            target.write(page)
    except (OSError, KeyError, ValueError, TypeError, AttributeError, ArithmeticError, RecursionError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
