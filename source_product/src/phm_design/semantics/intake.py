"""One-split intake for supervised designs or isolated raw waveform exploration.

Windows are explicit, half-open observation intervals. No ticket proximity
heuristic, missing-as-healthy convention, gap filling or implicit resampling.
Only explicitly bound channel values enter the numeric feature arrays.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
import csv
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ..composition import samples
from ..composition.search import capability_check
from ..design_input.samples import _number, _read, _rows, _target, _time, read_split
from ..industrial import telemetry
from ..industrial_contracts.contracts import IDENT
from ..io import digest


def headers():
    """CSV side tables. Replace only the train. prefix with validation. for evaluation."""
    return {
        "train.windows.csv": ["record_id", "physical_id", "session_id", "environment_id",
                              "start_utc", "end_utc"],
        "train.points.csv": ["physical_id", "source", "field", "time_utc", "available_utc",
                             "value", "unit", "quality"],
        "train.orders.csv": ["order_id", "physical_id", "record_id", "source", "confirmed_utc",
                             "status", "target"],
        "train.availability.csv": ["record_id", "physical_id", "available_utc", "source",
                                   "reference_id", "confirmed_utc", "status"],
    }


def unlabeled_headers():
    """Raw exploration has no target, orders, availability or confirmation columns."""
    fields = headers()
    return {
        "unlabeled.csv": fields["train.windows.csv"].copy(),
        "unlabeled.windows.csv": fields["train.windows.csv"],
        "unlabeled.points.csv": fields["train.points.csv"],
    }


def _check(ok, code, where, hint):
    if not ok:
        raise ValueError(f"{code}: {where} {hint}")


class _Batch:
    """Read only explicit filenames for this role and hash exactly the parsed CSV bytes."""

    def __init__(self, cards, obs, needs, root, role):
        self.cards, self.obs, self.root, self.role = cards, obs, root, role
        self.spec = cards["data"]["input"]
        self.cutoff = telemetry.utc(obs["as_of_utc"])
        self.exploring = role == "UNLABELED"
        self.delay = None if self.exploring else needs["decision_delay_s"]
        self.files = {}
        self.references = set()
        self.delay_max = self.label_lag_max = 0.0
        self.after_decision = 0
        self.receipts = 0
        self.offsets = []
        if self.spec["layout"] == "sequence":
            hz = self.spec["channels"][0]["sampling_hz"]
            self.offsets = [timedelta(microseconds=round(i * 1e6 / hz))
                            for i in range(self.spec["window_samples"] + 1)]

    def table(self, suffix):
        name = self.role.lower() + "." + suffix + ".csv"
        raw = _read(self.root, name)
        self.files[name] = sha256(raw).hexdigest()
        for line, row in _rows(raw, name, headers()["train." + suffix + ".csv"]):
            yield name, line, row

    def check_decision(self, end, where):
        if self.exploring:
            _check(end <= self.cutoff, "WINDOW_AFTER_AS_OF", where,
                   "观测窗口结束时间超过取数截点，请核实快照范围。")
            return
        _check((self.cutoff - end).total_seconds() >= self.delay, "DECISION_AFTER_AS_OF",
               where, "数据截点早于决策时刻，请使用已覆盖完整决策期的快照。")

    def arrival(self, event, received, end, bound, where):
        lag = (received - event).total_seconds()
        _check(lag >= 0, "ARRIVAL_BEFORE_EVENT", where, "可用时间早于观测，请核对时钟和时区。")
        if self.exploring:
            _check(received <= self.cutoff, "ARRIVAL_AFTER_AS_OF", where,
                   "测点可用时间超过快照截点，请核实导出时间和补录记录。")
        else:
            _check(received <= self.cutoff and (received - end).total_seconds() <= self.delay,
                   "LATE_FEATURE", where, "输入到达晚于决策或快照截点，请提前采集或调整决策时间。")
            _check(lag <= bound, "DELAY_BOUND_EXCEEDED", where,
                   "到达延迟超过声明上限，需核实历史补录及链路延迟。")
        self.delay_max = max(self.delay_max, lag)
        self.receipts += 1

    def feedback(self, records):
        """Join confirmed supervision only, never use maintenance fields as features."""
        history = self.obs["adapter"] == "historian"
        labels = {}
        for file, line, row in self.table("orders" if history else "availability"):
            where = f"{file}:{line}"
            rid = row["record_id"]
            rec = records.get(rid)
            _check(rec and rec["physical_id"] == row["physical_id"], "LABEL_JOIN", where,
                   "反馈必须同时匹配观测的物理设备和记录标识，不能按最近时间推断。")
            _check(row["source"] == self.obs["label"]["source"], "LABEL_SOURCE", where,
                   "请使用声明的监督来源。")
            ref = row["order_id" if history else "reference_id"]
            _check(0 < len(ref) <= 128 and ref.strip() == ref and ref.isprintable(),
                   "LABEL_REFERENCE", where, "填写可追溯的反馈编号，长度为 1 至 128，无首尾空白。")
            _check(rid not in labels and ref not in self.references, "AMBIGUOUS_FEEDBACK",
                   where, "同一窗口只能对应一个反馈编号，每个编号只能用于一个窗口。")
            _check(row["status"] == "CONFIRMED", "UNCONFIRMED_LABEL", where,
                   "只接收有证据的 CONFIRMED 标注，待核实的告警和检修建议不能充当真值。")
            confirmed = _time(row, "confirmed_utc", file, line)
            end = telemetry.utc(rec["end_utc"])
            self.check_decision(end, where)
            _check(end <= confirmed <= self.cutoff, "LABEL_TIME", where,
                   "请核对标注确认时间，必须处于窗口结束至快照截点之间。")
            if history:
                _target(row, self.cards["task"]["task"], self.role, file, line)
                labels[rid] = row["target"]
            else:
                # A single window receipt can disprove, but cannot certify, each field's SLA.
                last = telemetry.utc(rec["start_utc"]) + self.offsets[-2] if self.offsets else end
                bound = max(b["max_delay_s"] for b in self.obs["bindings"])
                self.arrival(last, _time(row, "available_utc", file, line), end, bound, where)
                labels[rid] = rec["label"]
            self.references.add(ref)
            lag = (confirmed - end).total_seconds()
            self.label_lag_max = max(self.label_lag_max, lag)
            self.after_decision += int(lag > self.delay)
        _check(len(labels) == len(records), "MISSING_FEEDBACK", self.role,
               f"有 {len(records) - len(labels)} 个窗口缺少确认依据，不能将缺失工单视为正常。")
        return labels

    def read(self, root):
        if not self.exploring:
            return samples(self.cards, root, self.role)
        # read_split uses the reserved target name for forbidden-input checks.
        # Its UNLABELED branch never reads a task, contract or label column.
        view = {"input": self.spec, "task": {"target": "target"}}
        rows, values = read_split(root, view, "UNLABELED")
        for row in rows:
            self.check_decision(telemetry.utc(row["end_utc"]), row["record_id"])
            row["role"] = "UNLABELED"
        return rows, values


def _windows(batch):
    """Build disjoint per-device intervals before opening any work-order file."""
    records, timelines = {}, defaultdict(list)
    size = (len(batch.offsets) - 1) * len(batch.spec["channels"])
    keys = headers()["train.windows.csv"][:4]
    for file, line, row in batch.table("windows"):
        where = f"{file}:{line}"
        rid = row["record_id"]
        _check(all(IDENT.fullmatch(row[k]) for k in keys),
               "WINDOW_ID", where, "四类标识须以字母开头，仅含英文、数字、点、横线和下划线。")
        _check(rid not in records, "DUPLICATE_WINDOW", where, "记录编号须在本批次内唯一。")
        _check(len(records) < telemetry.MAX_WINDOWS and (len(records) + 1) * size <= telemetry.MAX_VALUES,
               "WINDOW_BUDGET", where, "请在保留设备隔离的前提下缩小批次。")
        start, end = (_time(row, key, file, line) for key in ("start_utc", "end_utc"))
        _check(end - start == batch.offsets[-1], "WINDOW_DURATION", where,
               "请按声明的采样点数及频率划分左闭右开窗口。")
        batch.check_decision(end, where)
        records[rid] = row
        timelines[row["physical_id"]].append((start, end, rid))
    _check(records, "NO_WINDOWS", batch.role, "请提供可追溯的窗口清单。")
    for intervals in timelines.values():
        intervals.sort()
        for left, right in zip(intervals, intervals[1:]):
            _check(left[1] <= right[0], "AMBIGUOUS_WINDOW", right[2],
                   "同一物理设备的观测窗口重叠，无法唯一分配测点。")
    return records, timelines


def _points(batch, records, timelines):
    starts = {dev: [t[0] for t in intervals] for dev, intervals in timelines.items()}
    offsets = {delta: i for i, delta in enumerate(batch.offsets[:-1])}
    positions = {c["name"]: i for i, c in enumerate(batch.spec["channels"])}
    bindings = {(b["source"], b["field"]): b for b in batch.obs["bindings"]}
    width = len(positions)
    cells = {key: [None] * (width * len(offsets)) for key in records}
    for file, line, row in batch.table("points"):
        where = f"{file}:{line}"
        dev = row["physical_id"]
        event = _time(row, "time_utc", file, line)
        pos = bisect_right(starts.get(dev, ()), event) - 1
        _check(pos >= 0 and event < timelines[dev][pos][1], "UNASSIGNED_POINT", where,
               "测点未落入同一设备的任何窗口，请核对设备映射与时间范围。")
        start, end, rid = timelines[dev][pos]
        tick = offsets.get(event - start)
        _check(tick is not None, "OFF_GRID", where, "测点时刻与采样网格不符，不执行近邻对齐。")
        b = bindings.get((row["source"], row["field"]))
        _check(b, "UNMAPPED_POINT", where, "请将源系统和原始点号明确绑定到输入通道。")
        _check(row["unit"] == b["unit"], "UNIT_MISMATCH", where,
               "请核对单位，按统一量纲重新导出。")
        _check(row["quality"] == "GOOD", "POINT_QUALITY", where,
               "仅接收质量码 GOOD 的采样点，请先复核失效、占位或插补值。")
        batch.arrival(event, _time(row, "available_utc", file, line), end, b["max_delay_s"], where)
        slot = tick * width + positions[b["channel"]]
        _check(cells[rid][slot] is None, "DUPLICATE_POINT", where,
               "一条通道在同一采样时刻只能有一个有效观测。")
        cells[rid][slot] = _number(row, "value", file, line)
    for rid, data in cells.items():
        if None in data:
            tick, col = divmod(data.index(None), width)
            raise ValueError(f"MISSING_POINT: {rid} 通道 {batch.spec['channels'][col]['name']} "
                             f"第 {tick + 1} 个点缺失，请复核采集覆盖。")
    return cells


def _historian(batch):
    """Pivot to V7 in an ephemeral directory and run its canonical parser unchanged."""
    records, timelines = _windows(batch)
    labels = None if batch.exploring else batch.feedback(records)
    data = _points(batch, records, timelines)
    names = [c["name"] for c in batch.spec["channels"]]
    fields = headers()["train.windows.csv"]
    with TemporaryDirectory(prefix="phm-intake-") as tmp:
        root = Path(tmp)
        (root / "signals").mkdir()
        with (root / (batch.role.lower() + ".csv")).open("x", encoding="utf8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(fields if labels is None else [*fields, "target"])
            for rid, rec in records.items():
                row = [rec[k] for k in fields]
                if labels is not None:
                    row.append(labels[rid])
                writer.writerow(row)
        for rid, rec in records.items():
            # Only previously checked V7 identifiers may be used in generated filenames.
            start = telemetry.utc(rec["start_utc"])
            with (root / "signals" / f"{rid}.csv").open("x", encoding="utf8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow([batch.spec["time_field"], *names])
                for tick, offset in enumerate(batch.offsets[:-1]):
                    stamp = (start + offset).isoformat(timespec="microseconds").replace("+00:00", "Z")
                    left = tick * len(names)
                    writer.writerow([stamp, *data[rid][left:left + len(names)]])
        return batch.read(root)


def _indexed(batch):
    filename = batch.role.lower() + ".csv"
    expected = sha256(_read(batch.root, filename)).hexdigest()
    rows, values = batch.read(batch.root)
    _check(expected == sha256(_read(batch.root, filename)).hexdigest(), "INDEX_CHANGED",
           filename, "读取过程中索引发生变更，请锁定快照再提交。")
    batch.files[filename] = expected
    if not batch.exploring:
        batch.feedback({row["record_id"]: row for row in rows})
    return rows, values


def load_batch(cards, obs, needs, folder, role="TRAIN"):
    """Return (V7 rows, numeric values, provenance) or reject the complete split.

    Supervision may arrive after the decision but must be confirmed by the
    snapshot date. Historians carry per-point receipts. The V7 side table
    asserts only the latest arrival for a window, not individual point quality.
    """
    from .protocol import assess

    _check(role in ("TRAIN", "VALIDATION"), "INTAKE_ROLE", "role", "仅允许 TRAIN 或 VALIDATION。")
    _allow(assess(cards, obs, needs))
    capability_check(cards)
    return _collect(cards, obs, needs, folder, role)


def load_unlabeled(data, obs, folder):
    """Open only the explicitly unlabeled waveform partition, without a task.

    Late historian points are allowed up to the extract cutoff. Indexed
    waveforms do not establish receipt times. Neither path verifies deployment
    latency or establishes a healthy population.
    """
    from .protocol import assess_unlabeled

    _allow(assess_unlabeled(data, obs))
    _check(obs["label"] is None, "UNLABELED_ONLY", "label", "无标注探索需显式提交 null。")
    _check(data["input"]["layout"] == "sequence", "WAVEFORM_REQUIRED", "input",
           "请提供定长同步波形，不能用表格摘要代替原始采样。")
    return _collect({"data": data}, obs, None, folder, "UNLABELED")


def _allow(issues):
    for issue in issues:
        if issue["severity"] == "BLOCK":
            raise ValueError(f"{issue['code']}: {issue['path']} {issue['detail']} {issue['action']}")


def _collect(cards, obs, needs, folder, role):
    root = Path(folder).absolute()
    _check(".." not in root.parts and not any(p.is_symlink() for p in (root, *root.parents)),
           "INTAKE_ROOT", "raw/", "请使用无符号链接且无上级跳转的数据目录。")
    batch = _Batch(cards, obs, needs, root, role)
    history = obs["adapter"] == "historian"
    rows, values = _historian(batch) if history else _indexed(batch)
    audit = dict(
        schema="phm.autogen.intake.v1", role=role, adapter=obs["adapter"], records=len(rows),
        devices=len({row["physical_id"] for row in rows}), files=batch.files,
        as_of_utc=obs["as_of_utc"], label_source=None if batch.exploring else obs["label"]["source"],
        reference_hashes=sorted(digest(ref) for ref in batch.references),
        labels_after_decision=batch.after_decision,
        max_confirmation_lag_s=None if batch.exploring else batch.label_lag_max,
        arrival_scope="point" if history else "window_latest", receipts=batch.receipts,
        max_observed_delay_s=batch.delay_max if batch.receipts else None, point_quality_checked=history,
        record_sources_sha256=digest(sorted((row["record_id"], row["source_sha256"]) for row in rows)),
    )
    if batch.exploring:
        audit["deployment_timing_verified"] = False
        if not history:
            audit["arrival_scope"] = "unknown"
    return rows, values, audit
