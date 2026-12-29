"""Align headerless sensor CSVs on their recorded clock, without resampling.

A clock with minutes and seconds only cannot identify whole missing hours.
We retain source order and use the smallest plausible forward step at each
wrap. Elapsed values are relative coordinates, never absolute timestamps.
"""
from __future__ import annotations

import csv
from hashlib import sha256
import io
from itertools import accumulate
from pathlib import Path
import re

import numpy as np

from ..design_input.samples import _number, _read
from ..industrial_contracts.contracts import IDENT
from ..io import digest


_NS = 10 ** 9
_HOUR = 3600 * _NS
_MMSS = re.compile(r"([0-5][0-9]):([0-5][0-9])(?:\.([0-9]{1,9}))?")
_SECONDS = re.compile(r"([0-9]{1,10})(?:\.([0-9]{1,9}))?")


def _tick(text, wrapped, where):
    """Parse decimal timestamps directly as integer nanoseconds for exact comparisons."""
    match = (_MMSS if wrapped else _SECONDS).fullmatch(text)
    if not match:
        style = "MM:SS.s" if wrapped else "非负十进制秒数"
        raise ValueError(f"CLOCK_FORMAT: {where} 第一列需要{style}，小数最多九位。")
    sec = int(match[1]) * 60 + int(match[2]) if wrapped else int(match[1])
    frac = match[3 if wrapped else 2] or ""
    return sec * _NS + int(frac.ljust(9, "0"))


def _increments(stamps, wrapped):
    wraps, steps = [], []
    previous = None
    for i, stamp in enumerate(stamps):
        now = _tick(stamp, wrapped, f"第 {i+1} 行")
        if previous is not None:
            step = now - previous
            if not step:
                raise ValueError(f"CLOCK_DUPLICATE: 第 {i+1} 行与上一行时刻相同。")
            if step < 0:
                if not wrapped:
                    raise ValueError(f"CLOCK_REVERSED: 第 {i+1} 行时间回退，请检查顺序与时钟。")
                step += _HOUR
                wraps.append(i + 1)
            steps.append(step)
        previous = now
    return steps, wraps


def _validate_sources(sources):
    if type(sources) is not list or not 1 <= len(sources) <= 16:
        raise ValueError("CLOCK_SOURCES: 需要 1 至 16 份数据来源声明。")
    files, groups, names = set(), set(), []
    for i, source in enumerate(sources):
        if type(source) is not dict or set(source) != {"file", "group", "channels"}:
            raise ValueError(f"CLOCK_SOURCE_FIELDS: 来源 {i+1} 只接受 file、group 和 channels。")
        name, group, fields = source["file"], source["group"], source["channels"]
        if (type(name) is not str or not 1 <= len(name) <= 255 or not name.isprintable()
                or name != name.strip() or name in (".", "..") or any(c in name for c in "/\\:")
                or name.casefold() in files):
            raise ValueError("CLOCK_FILENAME: 文件名须唯一，不能包含路径或控制字符。")
        files.add(name.casefold())
        if type(group) is not str or not IDENT.fullmatch(group) or group.casefold() in groups:
            raise ValueError("CLOCK_GROUP: 通道组须有唯一的 ASCII 标识。")
        groups.add(group.casefold())
        if (type(fields) is not list or not 1 <= len(fields) <= 16 - len(names)
                or not all(type(c) is str and IDENT.fullmatch(c) for c in fields)):
            raise ValueError("CLOCK_CHANNELS: 每组须有通道，合计最多 16 个 ASCII 通道标识。")
        names.extend(fields)
    if len({c.casefold() for c in names}) != len(names):
        raise ValueError("CLOCK_DUPLICATE_CHANNEL: 各来源的通道名需全局唯一。")
    return names


def _columns(folder, source, stamps):
    name = source["file"]
    raw = _read(folder, name)
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"CLOCK_UTF8: {name} 请导出为 UTF-8 文件。") from exc
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    width = 1 + len(source["channels"])
    clock, values = [], []
    try:
        for i, row in enumerate(reader):
            if i >= 100_000:
                raise ValueError(f"CLOCK_SIZE: {name} 记录数超过 100000。")
            if len(row) != width:
                raise ValueError(f"CLOCK_WIDTH: {name} 第 {reader.line_num} 行应为 {width} 列。")
            if stamps is not None and (i >= len(stamps) or row[0] != stamps[i]):
                raise ValueError(f"CLOCK_ALIGNMENT: {name} 第 {reader.line_num} 行时间列与第一份文件不一致。")
            clock.append(row[0])
            values.append([_number(row, j, name, reader.line_num) for j in range(1, width)])
    except csv.Error as exc:
        raise ValueError(f"CLOCK_CSV: {name} 第 {reader.line_num} 行无法解析。") from exc
    if stamps is not None and len(stamps) != len(clock):
        raise ValueError(f"CLOCK_ALIGNMENT: {name} 行数与第一份文件不一致。")
    return clock, np.asarray(values, dtype=np.float64), sha256(raw).hexdigest()


def _partition(steps, train_end):
    # Compute twice the median in integer units to keep both acceptance limits inclusive.
    training = sorted(steps[:train_end - 1])
    twice = training[(len(training) - 1) // 2] + training[len(training) // 2]
    good = [3 * twice <= 8 * step <= 5 * twice for step in steps]
    breaks = [dict(left_row=i, right_row=i + 1, interval_s=step / _NS,
                   direction="short" if 2 * step < twice else "long")
              for i, (step, ok) in enumerate(zip(steps, good, strict=True), 1) if not ok]
    segments = np.cumsum([False, *(not ok for ok in good)], dtype=np.int64)
    return twice / (2 * _NS), breaks, segments


def load_series(folder, sources, *, clock="minute_second", train_end=None):
    """Return elapsed seconds, N×C values, zero-based contiguous run IDs and a JSON audit.

    Each source has file, group and channels in column order. Time tokens
    must match verbatim between files. No time sorting, interpolation or
    inferred missing samples. Only intervals wholly inside [0, train_end)
    determine the nominal cadence and the segmentation rule.
    """
    if type(clock) is not str or clock not in ("minute_second", "elapsed_seconds"):
        raise ValueError("CLOCK_MODE: 请选择 minute_second 或 elapsed_seconds。")
    channels = _validate_sources(sources)
    root = Path(folder).absolute()
    if ".." in root.parts or any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError("CLOCK_ROOT: 禁止符号链接和上级目录跳转。")
    stamps, blocks, files = None, [], []
    for src in sources:
        stamps, block, checksum = _columns(root, src, stamps)
        blocks.append(block)
        files.append(dict(file=src["file"], group=src["group"], channels=src["channels"].copy(),
                          sha256=checksum))
    n = len(stamps)
    train_end = n * 3 // 5 if train_end is None else train_end
    if type(train_end) is not int or not 3 <= train_end <= n:
        raise ValueError("CLOCK_TRAIN_END: 训练前缀至少需要三个采样点，不能超过文件长度。")
    wrapped = clock == "minute_second"
    steps, wraps = _increments(stamps, wrapped)
    elapsed = np.fromiter(accumulate(steps, initial=0), dtype=np.float64, count=n) / _NS
    if (np.diff(elapsed) <= 0).any():
        raise ValueError("CLOCK_PRECISION: 相对秒数超出可辨精度，请缩短采集时段。")
    median, breaks, segments = _partition(steps, train_end)
    audit = dict(schema="phm.autogen.discovery-clock.v1", clock=clock, records=n,
                 channels=channels, train_end=train_end, files=files,
                 clock_sha256=digest(stamps), train_clock_sha256=digest(stamps[:train_end]),
                 first_stamp=stamps[0], last_stamp=stamps[-1],
                 wraps=len(wraps), wrap_right_rows=wraps,
                 modulo_s=3600 if wrapped else None, absolute_time_known=False,
                 whole_hour_loss_detectable=False if wrapped else None,
                 time_basis="minimum_positive_modulo" if wrapped else "elapsed_from_first",
                 span_s=float(elapsed[-1]), median_interval_s=median, nominal_hz=1 / median,
                 cadence_scope="TRAIN_ONLY", regular_interval_s=[0.75 * median, 1.25 * median],
                 segments=int(segments[-1]) + 1, breaks=breaks, interpolated=False)
    return elapsed, np.concatenate(blocks, axis=1), segments, audit
