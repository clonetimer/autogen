"""Read one named split of a validated design-input contract, never sibling splits."""
from __future__ import annotations

from collections import defaultdict
import csv
from datetime import timedelta
import hashlib
import io
import math
from pathlib import Path

from ..industrial import telemetry
from ..industrial_contracts import ContractRejected
from ..industrial_contracts.contracts import IDENT, _fingerprint

_IDS = ["record_id", "physical_id", "session_id", "environment_id"]
_META = [*_IDS, "start_utc", "end_utc"]
_ROLES = ("TRAIN", "CALIBRATION", "VALIDATION", "UNLABELED")
_PROTECTED = telemetry.RESERVED | set(_META) | {"event_observed"}


def _reject(code, file, line, field, hint):
    raise ContractRejected(f"INPUT_{code} [{file}:{line} {field}] {hint}")


def _read(root, file):
    path = root / file
    try:
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            _reject("FILE", file, 1, "CSV", "请提供普通 CSV 文件，禁止符号链接")
        with path.open("rb") as stream:
            raw = stream.read(telemetry.MAX_BYTES + 1)
    except OSError as exc:
        raise ContractRejected(f"INPUT_READ [{file}:1 CSV] 无法读取文件，请检查路径和权限") from exc
    if not 0 < len(raw) <= telemetry.MAX_BYTES:
        _reject("SIZE", file, 1, "CSV", f"文件字节数必须在 1 到 {telemetry.MAX_BYTES} 之间")
    return raw


def _rows(raw, file, header):
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        prefix = raw[:exc.start]
        line = prefix.count(b"\n") + prefix.count(b"\r") - prefix.count(b"\r\n") + 1
        _reject("UTF8", file, line, "CSV", "请将文件保存为 UTF-8")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        actual = next(reader, None) or []
        if actual != header:
            col = next((i for i, pair in enumerate(zip(actual, header)) if pair[0] != pair[1]),
                       min(len(actual), len(header)))
            field = header[col] if col < len(header) else "CSV"
            _reject("HEADER", file, 1, field,
                    f"第 {col + 1} 列不符，表头必须严格按顺序为 {','.join(header)}")
        for row in reader:
            if len(row) != len(header):
                _reject("WIDTH", file, reader.line_num, "CSV",
                        f"应有 {len(header)} 列，实际 {len(row)} 列")
            yield reader.line_num, dict(zip(header, row, strict=True))
    except csv.Error as exc:
        raise ContractRejected(f"INPUT_CSV [{file}:{reader.line_num} CSV] 请检查引号和分隔符") from exc


def _number(row, field, file, line):
    text = row[field]
    if not telemetry.NUMBER.fullmatch(text):
        _reject("NUMBER", file, line, field, "需要数值，不允许空白、缺失值或非有限值")
    value = float(text)
    if not math.isfinite(value) or abs(value) > 1e12:
        _reject("RANGE", file, line, field, "请提供绝对值不超过 1e12 的有限数值")
    return value or 0.0


def _time(row, field, file, line):
    try:
        return telemetry.utc(row[field])
    except ContractRejected as exc:
        raise ContractRejected(
            f"INPUT_UTC [{file}:{line} {field}] 需要有效的 UTC 时间 YYYY-MM-DDTHH:MM:SS[.ffffff]Z"
        ) from exc


def _target(row, task, role, file, line):
    if role == "UNLABELED":
        return {}
    kind = task["kind"]
    if kind in ("classification", "anomaly_detection"):
        label = row["target"]
        if not IDENT.fullmatch(label) or label not in task["labels"]:
            _reject("LABEL", file, line, "target", "请填写 task.labels 中的一个类别标识")
        if role == "CALIBRATION" or (role == "TRAIN" and kind == "anomaly_detection"):
            if "healthy_label" not in task:
                _reject("HEALTHY", "contract.json", 1, "task.healthy_label", "请声明用于健康校准的类别")
            if label != task["healthy_label"]:
                _reject("HEALTHY", file, line, "target", "此集合仅允许已确认的健康样本")
    else:
        label = _number(row, "target", file, line)
    result = {"role": role, "label": label}
    if kind == "remaining_life":
        if label < 0:
            _reject("DURATION", file, line, "target", "剩余寿命或删失时间必须非负")
        if row["event_observed"] not in ("0", "1"):
            _reject("EVENT", file, line, "event_observed", "请填写 0（右删失）或 1（已发生）")
        result["event_observed"] = int(row["event_observed"])
    return result


def _explain_window(raw, file, record, channels, time_field, hz, policy):
    """Locate malformed cells on rejection only. The v5 parser controls acceptance."""
    start = telemetry.utc(record["start_utc"])
    n = policy["window_samples"]
    count = 0
    for line, row in _rows(raw, file, [time_field, *channels]):
        if count >= n:
            _reject("WINDOW", file, line, time_field, f"只允许一个窗口，共 {n} 行数据")
        gap = _time(row, time_field, file, line) - start
        if gap != timedelta(microseconds=round(count * 1e6 / hz)):
            _reject("SAMPLING", file, line, time_field, f"时间须从 start_utc 开始，按 {hz} Hz 连续采样")
        for name in channels:
            _number(row, name, file, line)
        count += 1
    if count != n:
        _reject("WINDOW", file, count + 2, time_field, f"应有 {n} 行数据，实际 {count} 行")
    if telemetry.utc(record["end_utc"]) - start != timedelta(microseconds=round(n * 1e6 / hz)):
        _reject("END", file, count + 1, "end_utc", "索引结束时间应为最后一行的下一个采样时刻")


def _waveforms(root, spec, names, records, role):
    params = dict(
        channels=names, time_field=spec["time_field"], hz=spec["channels"][0]["sampling_hz"],
        policy={"window_samples": spec["window_samples"], "signatures": [],
                "statistics": {c["name"]: c.get("statistic", "mean") for c in spec["channels"]}},
    )
    values, sources, signals, devices = {}, set(), set(), {}
    for record in records:
        rid = record["record_id"]
        file = f"signals/{rid}.csv"
        raw = _read(root, file)
        digest = hashlib.sha256(raw).hexdigest()
        if digest in sources:
            _reject("DUPLICATE_BYTES", file, 1, "CSV", "请勿将同一份波形重复登记")
        sources.add(digest)
        record["source_sha256"] = digest
        try:
            window, = telemetry.read_windows(root / file, record, single=True, **params)
        except ContractRejected as exc:
            _explain_window(raw, file, record, **params)
            raise ContractRejected(f"INPUT_WINDOW [{file}:1 CSV] 波形校验失败 {exc}") from exc
        except OSError as exc:
            raise ContractRejected(f"INPUT_READ [{file}:1 CSV] 无法复核波形文件") from exc
        signal = window.signal_sha256
        if signal in signals:
            _reject("DUPLICATE_SIGNAL", file, 2, "CSV", "时间和数值均与另一份波形重复")
        signals.add(signal)
        points = window.values
        if role == "TRAIN" and any(row != points[0] for row in points):
            owner = devices.setdefault(_fingerprint(points), record["physical_id"])
            if owner != record["physical_id"]:
                _reject("SHIFTED_COPY", file, 2, "physical_id", "不同设备的非恒定波形完全相同，请核对来源")
        values[rid] = points
    return values


def index_header(contract, role):
    """Ordered columns shared by the acquisition specification and the reader."""
    header = list(_META)
    if role != "UNLABELED":
        header.append("target")
        if contract["task"]["kind"] == "remaining_life":
            header.append("event_observed")
    if contract["input"]["layout"] == "tabular":
        header.extend(item["name"] for item in contract["input"]["channels"])
    return header


def read_split(root, contract, role):
    """Return (v5 record cards, numeric arrays by record ID) for one split only.

    The caller validates contract.json and audits boundaries between splits.
    Table digests identify canonical named features, not unique measurements.
    """
    if role not in _ROLES:
        _reject("ROLE", "contract.json", 1, "role", "不支持的数据角色")
    file = role.lower() + ".csv"
    root = Path(root).absolute()
    if ".." in root.parts or any(p.is_symlink() for p in (root, *root.parents)):
        _reject("ROOT", file, 1, "CSV", "请使用无符号链接、无上级跳转的输入目录")
    task, spec = contract["task"], contract["input"]
    names = [c["name"] for c in spec["channels"]]
    sequence = spec["layout"] == "sequence"
    if sequence:
        rates = {c["sampling_hz"] for c in spec["channels"]}
        if len(rates) != 1 or not 1e-6 <= min(rates) <= 1e6:
            _reject("SAMPLING", "contract.json", 1, "input.channels.sampling_hz",
                    "一个波形文件须使用相同的采样率，范围为 1e-6 至 1e6 Hz")
    fields = [*names, spec["time_field"]] if sequence else names
    seen = _PROTECTED | {task["target"].lower()}
    for name in fields:
        if not IDENT.fullmatch(name) or name.lower() in seen:
            _reject("FIELD", "contract.json", 1, name, "时间及输入通道须唯一，且不得使用目标或保留字段")
        seen.add(name.lower())
    header = index_header(contract, role)
    per_record = len(names) * spec.get("window_samples", 1)
    records, values, ids = [], {}, set()
    intervals = defaultdict(list)
    for line, row in _rows(_read(root, file), file, header):
        size = len(records) + 1
        if size > telemetry.MAX_WINDOWS or size * per_record > telemetry.MAX_VALUES:
            _reject("SIZE", file, line, "CSV", "记录数或采样值总数超出单个集合的上限")
        for field in _IDS:
            if not IDENT.fullmatch(row[field]):
                _reject("ID", file, line, field, "标识须匹配 [A-Za-z][A-Za-z0-9_.-]{0,95}")
        rid = row["record_id"]
        if rid in ids:
            _reject("DUPLICATE_ID", file, line, "record_id", "记录标识必须唯一")
        ids.add(rid)
        start, end = (_time(row, field, file, line) for field in ("start_utc", "end_utc"))
        if start >= end:
            _reject("TIME", file, line, "end_utc", "结束时间必须晚于开始时间")
        intervals[row["physical_id"]].append((start, end, line))
        record = {field: row[field] for field in _META}
        record.update(_target(row, task, role, file, line))
        if not sequence:
            values[rid] = [_number(row, name, file, line) for name in names]
            record["source_sha256"] = _fingerprint(dict(zip(names, values[rid], strict=True)))
        records.append(record)
    if not records:
        _reject("EMPTY", file, 2, "CSV", "请至少提供一条记录")
    for timeline in intervals.values():
        timeline.sort()
        for left, right in zip(timeline, timeline[1:]):
            if left[1] > right[0]:
                _reject("OVERLAP", file, right[2], "start_utc", f"与同设备第 {left[2]} 行的观测区间重叠")
    if sequence:
        values = _waveforms(root, spec, names, records, role)
    return records, values
