"""Partition a declared, synchronous raw scan into adjacent unlabeled V7 windows.

A sample ordinal establishes order, never the actual clock or delivery time.
The supplied UTC origin and rate are assumptions that must come from acquisition.
"""
from __future__ import annotations

import csv
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize

from ..design_input.samples import _number, _read, _rows
from ..industrial import telemetry
from ..industrial_contracts.contracts import IDENT
from ..io import digest
from .intake import _allow, load_unlabeled, unlabeled_headers
from .protocol import assess_unlabeled


def _path(name):
    path = Path(name).absolute()
    if ".." in path.parts or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("CONTINUOUS_PATH: 请使用无符号链接及上级跳转的路径。")
    return path


def _stamp(t):
    return t.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _fields(spec, obs):
    if obs["adapter"] != "v7":
        raise ValueError("CONTINUOUS_ADAPTER: 连续导出请声明 v7 波形适配器。")
    by_name = {b["channel"]: b["field"] for b in obs["bindings"]}
    fields = [by_name[c["name"]] for c in spec["channels"]]
    keys = [normalize("NFKC", name).strip().casefold() for name in fields]
    forbidden = {"sample_index", spec["time_field"].casefold()}
    if len(keys) != len(set(keys)) or forbidden.intersection(keys):
        raise ValueError("CONTINUOUS_FIELDS: 导出列名必须唯一且不能复用序号或时间列。")
    return fields


def _windows(raw, filename, fields, n):
    window = []
    count = 0
    for line, row in _rows(raw, filename, ["sample_index", *fields]):
        if row["sample_index"] != str(count):
            raise ValueError(f"SAMPLE_INDEX: 第 {line} 行应为 {count}，采样序号从 0 开始逐行加 1。")
        count += 1
        if count > n * telemetry.MAX_WINDOWS or count * len(fields) > telemetry.MAX_VALUES:
            raise ValueError("CONTINUOUS_SIZE: 样本数超限，请按完整窗口分批并核实各批起始时刻。")
        window.append([_number(row, name, filename, line) for name in fields])
        if len(window) == n:
            yield window
            window = []
    if not count or window:
        raise ValueError(f"INCOMPLETE_WINDOW: 共 {count} 个采样点，须为 {n} 的正整数倍，不补点或丢尾。")


def _convert(data, obs, raw, filename, fields, root, ids, start):
    spec = data["input"]
    names = [c["name"] for c in spec["channels"]]
    rate = spec["channels"][0]["sampling_hz"]
    n = spec["window_samples"]
    period_us = round(n * 1e6 / rate)
    offsets = [timedelta(microseconds=round(i * 1e6 / rate)) for i in range(n)]
    cutoff = telemetry.utc(obs["as_of_utc"])
    prefix = "wave_" + digest([ids[0], ids[1], _stamp(start)])[:24]
    (root / "signals").mkdir()
    with (root / "unlabeled.csv").open("x", encoding="utf8", newline="") as index:
        writer = csv.writer(index, lineterminator="\n")
        writer.writerow(unlabeled_headers()["unlabeled.csv"])
        left = start
        for i, values in enumerate(_windows(raw, filename, fields, n)):
            boundary_us = round((i + 1) * n * 1e6 / rate)
            if boundary_us != (i + 1) * period_us:
                raise ValueError("CLOCK_GRID: 窗口边界出现微秒舍入漂移，请调整窗口点数。")
            try:
                end = start + timedelta(microseconds=boundary_us)
            except OverflowError as exc:
                raise ValueError("CONTINUOUS_CLOCK: 请核实采样率和起始时刻。") from exc
            if end > cutoff:
                raise ValueError("WINDOW_AFTER_AS_OF: 窗口超出快照时间，请核对时间基准。")
            rid = f"{prefix}_{i:05d}"
            writer.writerow([rid, *ids, _stamp(left), _stamp(end)])
            with (root / "signals" / f"{rid}.csv").open("x", encoding="utf8", newline="") as stream:
                out = csv.writer(stream, lineterminator="\n")
                out.writerow([spec["time_field"], *names])
                for offset, vector in zip(offsets, values, strict=True):
                    out.writerow([_stamp(left + offset), *vector])
            left = end
    rows, _, audit = load_unlabeled(data, obs, root)
    return dict(schema="phm.autogen.continuous.v1", role="UNLABELED",
                source_sha256=sha256(raw).hexdigest(), index_sha256=audit["files"]["unlabeled.csv"],
                record_sources_sha256=audit["record_sources_sha256"],
                data_sha256=digest(data), observations_sha256=digest(obs),
                windows=len(rows), samples=n * len(rows), channels=len(names), sampling_hz=rate,
                window_samples=n, start_utc=_stamp(start), end_utc=_stamp(left),
                clock_basis="DECLARED_START_AND_RATE", deployment_timing_verified=False)


def split_csv(data, obs, file, folder, *, physical_id, session_id, environment_id, start_utc):
    """Validate the whole scan before publishing a new directory. Return an audit receipt."""
    _allow(assess_unlabeled(data, obs))
    fields = _fields(data["input"], obs)
    ids = (physical_id, session_id, environment_id)
    if not all(type(v) is str and IDENT.fullmatch(v) for v in ids):
        raise ValueError("CONTINUOUS_ID: 请核实设备、会话和工况标识。")
    start = telemetry.utc(start_utc)
    source, target = _path(file), _path(folder)
    if target.exists():
        raise FileExistsError(f"OUTPUT_EXISTS: {target}")
    raw = _read(source.parent, source.name)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        root = Path(tmp)
        receipt = _convert(data, obs, raw, source.name, fields, root, ids, start)
        target.mkdir(mode=0o700)
        try:
            (root / "signals").rename(target / "signals")
            (root / "unlabeled.csv").rename(target / "unlabeled.csv")
        except OSError:
            if (target / "signals").exists() and not (root / "signals").exists():
                (target / "signals").rename(root / "signals")
            if not any(target.iterdir()):
                target.rmdir()
            raise
    return receipt
