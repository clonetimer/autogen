"""Render an offline PHM replay as a standalone, read-only HTML report."""
import argparse
from html import escape
import json
import math
from pathlib import Path

LIMIT = 200
STATES = {"NORMAL": "正常", "WATCH": "关注", "ALARM": "告警", "UNKNOWN": "未知"}
EVENTS = {"OPEN": "触发", "CLOSE": "解除", None: ""}
AGREEMENT = {"AGREE": "一致", "REVIEW_DISAGREEMENT": "冲突待复核",
             "INSUFFICIENT": "证据不足", None: "未记录"}
ORIGIN = {"synthetic": "合成数据", "measured": "实测数据（自述）",
          "native_physics_simulation": "物理仿真数据"}

CSS = """
*{box-sizing:border-box}body{margin:0;background:#f1f4f7;color:#172f43;
font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1240px;margin:auto;padding:24px}header,section{padding:22px 26px;border-radius:12px}
header{background:#142e43;color:white;border-top:5px solid #18b6ac}
h1,h2,p{margin:0}h1{font-size:26px;margin:6px 0}h2{font-size:19px}
header small{color:#91e4d8;letter-spacing:1px}header p{color:#d8e6ed}
section{margin:16px 0;background:white;border:1px solid #dae3ea}
section p,footer{color:#495f71;font-size:14px;margin-top:8px}
.summary{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:16px}
.summary div{padding:10px 14px;background:#234158;border-radius:6px;color:#d8e6ed}
.summary b{display:block;font-size:22px;color:white}
svg{display:block;width:100%;min-width:570px}svg text{fill:#496071;font-size:14px}
.scroll{overflow:auto;margin-top:10px}table{width:100%;border-collapse:collapse;font-size:14px}
td,th{padding:9px 10px;text-align:left;border-bottom:1px solid #e3eaee}
th{background:#edf3f7;white-space:nowrap}td{overflow-wrap:anywhere;min-width:70px}
td:first-child{min-width:40px}td:nth-child(2){min-width:118px}tr:nth-child(even){background:#fafcfd}
.NORMAL,.close{color:#007066}.ALARM,.open{color:#b53c1b}.WATCH,.review{color:#8b5100}
.review{background:#fff0d2;font-weight:700}.UNKNOWN{color:#556980}
.note{background:#fff4de;color:#734509;padding:8px}footer{overflow-wrap:anywhere}
@media(max-width:720px){main{padding:8px}section,header{padding:14px}.summary{grid-template-columns:1fr 1fr}}
@media print{main{padding:0}.scroll{overflow:visible}tr,svg{break-inside:avoid}td,th{font-size:10px;padding:4px}
header,header p,header small,.summary div,.summary b{background:white;color:#172f43}}
"""


def text(value):
    return escape(str(value))


def index(row):
    if row["health"] is None:
        return None
    value = row["health"]["health_index"]
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("Invalid health index")
    return value


def chart(rows):
    """Break the path at missing values. Events use shape as well as color."""
    parts = ['<svg viewBox="0 0 970 230" role="img" aria-label="按窗口显示的健康指数">']
    for step in range(5):
        y = 16 + step*44
        parts.append(f'<text x="2" y="{y+5}">{1-step/4:.2f}</text>'
                     f'<path stroke="#dbe4ea" d="M48 {y}H948"/>')
    n = len(rows)
    ticks = {round(i*(n-1)/min(9, max(n-1, 1))) for i in range(min(10, n))}
    previous = None
    for i, row in enumerate(rows):
        x = 498 if n == 1 else round(48 + 900*i/(n-1), 2)
        if i in ticks:
            parts.append(f'<text x="{x}" y="217" text-anchor="middle">{i+1}</text>')
        value = index(row)
        if value is None:
            previous = None
            continue
        y = round(192 - 176*value, 2)
        if previous:
            parts.append(f'<path stroke="#087d83" stroke-width="2.5" d="M{previous}L{x} {y}"/>')
        previous = f"{x} {y}"
        if row["event"] == "OPEN":
            mark = '<path fill="#b53c1b" d="M0 -8L8 6H-8Z"/>'
        elif row["event"] == "CLOSE":
            mark = '<rect fill="#007066" x="-6" y="-6" width="12" height="12"/>'
        else:
            mark = f'<circle fill="#087d83" r="{4 if n < 50 else 2}"/>'
        parts.append(f'<g transform="translate({x} {y})"><title>窗 {i+1} · {value:.3f} '
                     f'{EVENTS[row["event"]]}</title>{mark}</g>')
    return "".join(parts) + "</svg>"


def _number(value, *, probability=False):
    if value is None:
        return "—"
    if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
            or (probability and not 0 < value <= 1)):
        raise ValueError("Invalid calibration result")
    return f"{value:.5g}"


def alarm_policy(fit, rows):
    policy = fit["policy"]
    high, low = text(policy["raise_windows"]), text(policy["clear_windows"])
    config = fit.get("calibration")
    if config is None:
        if any(row.get("calibrated") is not None for row in rows):
            raise ValueError("Calibration receipt required")
        return (f"最大绝对偏离达到 {text(policy['warning_z'])} 时进入关注范围，"
                f"连续 {high} 窗达到 {text(policy['alarm_z'])} 触发告警，"
                f"连续 {low} 窗不超过 {text(policy['clear_z'])} 解除。")
    method = {"knn": "第 3 近邻距离", "peak_z": "最大绝对偏离"}[config["method"]]
    unit = {"physical_id": "设备", "session_id": "采集会话"}[config["unit"]]
    alpha = config["alpha"]
    _number(alpha, probability=True)
    first = rows[0]["calibrated"]
    if not first or first["status"] == "ABSTAIN":
        n = text((first or {}).get("n", 0))
        return (f"本工况有 {n} 个可用校准组，按{unit}分组。校准证据不足，"
                "告警状态未知，不回退到固定阈值。")
    if first["status"] != "READY":
        raise ValueError("Unknown calibration status")
    return (f"本工况按{unit}划分为 {text(first['n'])} 个健康校准组。"
            f"用{method}评分，分数严格高于 {_number(first['threshold'])} 时达到单窗告警条件。"
            f"秩 p 值越小，偏离越罕见。p ≤ {2 * alpha:.5g} 时关注，"
            f"连续 {high} 窗 p ≤ {alpha:.5g} 触发告警，连续 {low} 窗 p &gt; {3 * alpha:.5g} 解除。"
            "图中指数和部件假设仍依据通道偏离。")


def detail(i, row, calibrated=False):
    state, event, agreement = row["state"], row["event"], row.get("evidence_agreement")
    flag = ' class="review"' if agreement == "REVIEW_DISAGREEMENT" else ""
    model = (row["model_prediction"] or {}).get("predicted_label", "未判定")
    loc = row["localization"] or {}
    matches = "<br>".join(f'{text(c["component"])} · {text(c["fault_id"])}'
                          for c in loc.get("candidates", []))
    status = loc.get("status")
    if status == "ALTERNATIVES":
        matches = "互斥候选<br>" + matches
    if not matches:
        matches = {"UNKNOWN": "未匹配", "ABSTAIN": "定位拒答",
                   "UNSUPPORTED": "无可用规则"}.get(status, "缺少健康参考")
    deviations = []
    for channel, z in (row["health"] or {}).get("channel_z", {}).items():
        if type(z) not in (int, float) or not math.isfinite(z):
            raise ValueError("Invalid channel deviation")
        deviations.append(f"{text(channel)} {z:+.2f}")
    score = "—" if index(row) is None else f"{index(row):.3f}"
    extra = ""
    if calibrated:
        result = row["calibrated"] or {}
        p = _number(result.get("p_value"), probability=True)
        extra = f'<td>{_number(result.get("score"))}</td><td>{p}</td>'
    return (f'<tr><td>{i}</td><td>{text(row["decision_utc"]).replace("T", "<br>", 1)}</td>'
            f'<td class="{text(state)}"><b>{STATES[state]}</b> {EVENTS[event]}</td>'
            f'<td>{score}</td>{extra}<td>{text(model)}</td><td>{matches}</td>'
            f'<td>{"<br>".join(deviations) or "—"}</td><td{flag}>{AGREEMENT[agreement]}</td></tr>')


def event_section(report, truth):
    """Evaluate only after inference and bind the labels to this exact run."""
    from phm_design.industrial.events import evaluate_events

    summary = evaluate_events(report, truth)
    names = {"DETECTED": "命中", "MISSED": "漏检", "UNKNOWN": "无法判定"}
    details = []
    for event in summary["events"][:LIMIT]:
        delay = _number(event["delay_seconds"])
        covered = event["alarm_windows"]
        length = event["last_window"] - event["first_window"] + 1
        details.append(f'<tr><td>{text(event["event_id"])}</td>'
                       f'<td>{event["first_window"]}–{event["last_window"]}</td>'
                       f'<td>{names[event["status"]]}</td>'
                       f'<td>{"是" if event["active_at_onset"] else "—"}</td>'
                       f'<td>{covered}/{length}</td>'
                       f'<td>{event["first_open_window"] or "—"}</td><td>{delay}</td></tr>')
    false = summary["false_alarm_windows"]
    where = "、".join(map(str, false[:12])) + (" 等" if len(false) > 12 else "")
    note = f'<p class="note">事件区间外触发告警的窗口为 {where}。</p>' if false else ""
    if summary["event_count"] > LIMIT:
        note += f"<p>明细只展示前 {LIMIT} 个事件，汇总覆盖全部事件。</p>"
    table = (f'<div class="scroll"><table><thead><tr><th>事件</th><th>窗口范围</th>'
             f'<th>结果</th><th>延续前窗告警</th><th>告警覆盖窗</th>'
             f'<th>区间首触发窗</th><th>延迟（秒）</th></tr></thead>'
             f'<tbody>{"".join(details)}</tbody></table></div>') if details else ""
    return (f'<section><h2>故障事件核对</h2><p>共 {summary["event_count"]} 个标注事件，'
            f'命中 {summary["detected_events"]} 个，漏检 {summary["missed_events"]} 个，'
            f'无法判定 {summary["unknown_events"]} 个。可评分正常时长 '
            f'{_number(summary["scored_normal_seconds"])} 秒，误报 {len(false)} 次。</p>'
            f'{note}{table}<p>只有事件区间内新触发的告警计为命中。'
            '提前触发的持续告警可能覆盖故障窗，仍按区间外触发计误报。'
            '延迟从事件首窗起点算至首次触发时刻。事件标注仅用于回放后核对。</p></section>')


def render(report, *, truth=None):
    rows, fit, run = report["windows"], report["fit"], report["run"]
    if (report["schema"] != "phm.autogen.industrial-replay.v1" or not rows
            or len(rows) != report["window_count"] or fit["equipment_id"] != run["equipment_id"]):
        raise ValueError("Expected a complete industrial replay")
    shown = rows[:LIMIT]
    note = (f'<p class="note">共 {len(rows)} 窗。图表与明细仅显示前 {LIMIT} 窗，'
            '汇总覆盖全部窗口。完整记录请查阅原始 JSON。</p>' if len(rows) > LIMIT else "")
    conflicts = [i for i, row in enumerate(rows, 1)
                 if row.get("evidence_agreement") == "REVIEW_DISAGREEMENT"]
    count = len(conflicts) if all("evidence_agreement" in row for row in rows) else "未记录"
    calibrated = fit.get("calibration") is not None
    evidence = "校准后的单窗关注条件" if calibrated else "单窗偏离"
    extra = "<th>分数</th><th>秩 p 值</th>" if calibrated else ""
    if conflicts:
        where = "、".join(map(str, conflicts[:12])) + (" 等" if len(conflicts) > 12 else "")
        note += f'<p class="note">请复核第 {where} 窗，模型判断与{evidence}不一致。</p>'
    policy = fit["policy"]
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>设备健康回放 · {text(run['physical_id'])}</title><style>{CSS}</style><body><main>
<header><small>PHM AutoDesign　/　离线回放　·　训练来源为{ORIGIN.get(fit['origin'], '未知来源')}</small>
<h1>{text(run['physical_id'])}　设备健康回放</h1>
<p>设备卡 {text(fit['equipment_id'])}　·　工况 {text(run['environment_id'])}　·　会话 {text(run['session_id'])}</p>
<div class="summary"><div>末窗状态<b>{STATES[rows[-1]['state']]}</b></div>
<div>窗口总数<b>{len(rows)}</b></div><div>告警触发次数<b>{sum(r['event']=='OPEN' for r in rows)}</b></div>
<div>证据冲突窗数<b>{count}</b></div></div></header>
<section><h2>健康指数趋势</h2><p>{text(rows[0]['start_utc'])} 至 {text(rows[-1]['decision_utc'])}　·　
每窗 {text(policy['window_samples'])} 点　·　{ text(fit['sampling_hz']) } Hz</p>{note}
<div class="scroll">{chart(shown)}</div>
<p>横轴为窗口序号，纵轴为健康指数。<b class="open">▲ 触发告警</b>　<b class="close">■ 解除告警</b>　缺少健康参考时折线留空。</p>
<p>越接近 1，窗口越接近健康参考。{alarm_policy(fit, rows)}</p></section>
{event_section(report, truth) if truth is not None else ""}
<section><h2>逐窗复核</h2><p>通道偏离按健康参考尺度计算，正值偏高，负值偏低。证据比较模型分类和{evidence}，告警另计持续时间。</p>
<div class="scroll"><table><thead><tr><th>窗</th><th>决策时间 UTC</th><th>状态</th><th>指数</th>
{extra}<th>模型类别</th><th>部件与故障假设</th><th>通道偏离</th><th>证据</th></tr></thead>
<tbody>{''.join(detail(i, r, calibrated) for i, r in enumerate(shown, 1))}</tbody></table></div></section>
<footer>定位方式 {text(fit['localization_backend'])}　·　匹配的假设仍需核实。健康指数不能换算为剩余寿命或失效概率。
仅供离线研究和人工复核，不用于设备控制。<br>观测文件 SHA-256　{text(run['source_sha256'])}</footer>
</main></body></html>"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--event-truth", type=Path,
                        help="Optional post-hoc event labels (requires phm_design)")
    args = parser.parse_args(argv)
    try:
        if args.event_truth is None:
            page = render(json.loads(args.input.read_text(encoding="utf-8")))
        else:
            from phm_design.industrial_contracts.json_io import read_json, read_replay_json
            truth = read_json(args.event_truth)
            if not isinstance(truth, dict):
                parser.error("Expected an event truth document")
            page = render(read_replay_json(args.input), truth=truth)
        with args.output.open("x", encoding="utf-8") as target:
            target.write(page)
    except (OSError, KeyError, ValueError, TypeError, AttributeError, ArithmeticError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
