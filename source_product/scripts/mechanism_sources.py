"""Fixed, label-free sample slices for the public research kit v1.

Use samples(folder, dataset_id, motor_zip=..., chiller_zip=...). The two
original archives are optional. With no corresponding archive that case
is reference-only. Neither labels nor model output files are read here.

Return (ids, units, values, segment_ids, train_end, scope_note). Only
values[:train_end] and segments[:train_end] can support graph discovery.
"""
from __future__ import annotations

from contextlib import contextmanager
import csv
from datetime import datetime, timedelta
import hashlib
import io
from itertools import islice
from pathlib import Path
from tempfile import TemporaryFile
from zipfile import BadZipFile, ZipFile

import numpy as np

from phm_design.composition.documents import load_file
from phm_design.discovery import load_series, validate


_WIND = ["front", "rear", "stator", "outside", "inside", "oil_in", "oil", "rpm", "oil_p", "wind"]
_MOTOR = ["u_q", "coolant", "stator_winding", "u_d", "stator_tooth", "motor_speed",
          "i_d", "i_q", "pm", "stator_yoke", "ambient", "torque"]
_CHILLER = ["CWL_SEC_CW_FLOW", "CWL_SEC_RW_TEMP", "CWL_SEC_SW_TEMP", "CWL_SEC_LOAD",
            "CWL_SEC_DP", "CWL_SEC_DPSPT", "OA_TEMP", "OA_TEMP_WB", "TWV_CTRL",
            *[f"CT_FAN_SPD_{prefix}{n}" for prefix in ("", "CTRL_") for n in (1, 2, 3)]]
_MOTOR_BYTES = 300_061_411
_MOTOR_ROWS = 15_964
_MOTOR_SHA256 = "78f3d150f0f2ad9c5dc7ff24dd12c00d386ad530f48c1589ad24fcd88867d3ad"
_CYCLES = 2205
_CHILLER_ROWS = 30_000
_CHILLER_MEMBER = "LBNL_FDD_Dataset_Chiller_Plant/ChillerPlant.csv"
_CHILLER_SIZE = 1_225_308_298
# Figshare 39742828, inclusive start and exclusive end offsets.
_RANGES = [
    ("chillerhead.bin", 0, 115_077_101, "f96fb54234d3a179a0c186dade0aae457f2a28e17af80613a30a74c3a39bf382"),
    ("chillertail.bin", 1_225_177_226, _CHILLER_SIZE, "3e9f8a05e365b92ba13684a5119d414b89a9b91141d859dd2d4a597309c71131"),
]


def _check(ok, code):
    if not ok:
        raise ValueError("MECHANISM_SAMPLES_" + code)


def _regular(path, limit):
    if (any(p.is_symlink() for p in (path, *path.absolute().parents)) or not path.is_file()
            or not 0 < path.stat().st_size <= limit):
        raise ValueError("MECHANISM_SAMPLES_FILE: " + path.name)
    return path


def _lines(f):
    while True:
        line = f.readline(8193)
        if not line:
            return
        _check(len(line) <= 8192, "ROW_SIZE")
        yield line


def _rows(f, header):
    # The supported exports use unquoted numeric fields and one physical line per row.
    reader = csv.reader(_lines(f), strict=True, quoting=csv.QUOTE_NONE)
    _check(next(reader, None) == header, "HEADER")
    for row in reader:
        _check(len(row) == len(header), "WIDTH")
        yield row


def _metro(folder):
    config = load_file(folder / "config.json")
    ids = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs"]
    _check(validate(config) == ids and config["unit"] == "bar" and config["clock"] == "elapsed_seconds"
           and config["origin"] == "measured" and len(config["sources"]) == 1
           and config["sources"][0]["file"] == "pressure.csv", "METRO_CONFIG")
    t, x, s, audit = load_series(folder, config["sources"], clock=config["clock"])
    _check(len(t) == 12_000 and audit["median_interval_s"] == 10.0, "METRO_CLOCK")
    return (ids, ["bar"]*5, x, s, 7200,
            "MetroPT-3 压力节选 12000 行，取前 7200 行。使用相对秒数，未采用漏气报告，健康状态未知。")


def _hydraulic(path):
    channels = ["TS1", "TS2", "TS3", "TS4"]
    x = np.empty((_CYCLES*60, 4))
    with _regular(path, 16 << 20).open(encoding="utf-8-sig", newline="") as f:
        n = 0
        for row in _rows(f, ["cycle_id", "sample_in_cycle", *channels]):
            _check(n < len(x) and row[:2] == [str(n//60+1), str(n % 60)], "CYCLE_ORDER")
            x[n] = row[2:]
            n += 1
        _check(n == len(x) and np.isfinite(x).all(), "HYDRAULIC")
    cut = (_CYCLES*3//5)*60
    return (channels, ["°C"]*4, x, np.arange(len(x))//60, cut,
            f"液压台架前 {cut//60} 个完整周期，每周期 60 点。未读取状态表，周期编号只用于分段。")


def _wind(path):
    # Exactly one physical turbine. Power is omitted because the two unit declarations differ.
    x = np.empty((365*144, len(_WIND)))
    s = np.zeros(len(x), dtype=np.int64)
    previous = None
    n = cut = 0
    with _regular(path, 32 << 20).open(encoding="utf-8-sig", newline="") as f:
        for row in _rows(f, ["utc", *_WIND, "power"]):
            stamp = datetime.fromisoformat(row[0])
            _check(stamp.year == 2021 and stamp.tzinfo is None and stamp.minute % 10 == 0
                   and not stamp.second and not stamp.microsecond and row[0] == str(stamp), "WIND_TIME")
            if previous is not None:
                _check(previous < stamp and n < len(x), "WIND_ORDER")
                s[n] = s[n-1] + int(stamp-previous != timedelta(minutes=10))
            if stamp.month <= 6:
                cut += 1
            x[n] = row[1:-1]
            previous = stamp
            n += 1
    _check(0 < cut < n and not np.isinf(x[:n]).any(), "WIND")
    return (_WIND.copy(), ["°C"]*7+["RPM", "bar", "m/s"], x[:n], s[:n], cut,
            f"仅 WT1 的 2021 年 1–6 月，共 {cut} 行。保留缺测，排除单位冲突的功率列。未做六折迁移评估。")


@contextmanager
def _chiller_file(path):
    if path.is_dir():
        # Two audited byte ranges of the source ZIP. Only open the first, complete scenario.
        with TemporaryFile() as buf:
            for name, start, end, digest in _RANGES:
                h = hashlib.sha256()
                buf.seek(start)
                with _regular(path/name, end-start).open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        buf.write(chunk)
                        h.update(chunk)
                _check(buf.tell() == end and h.hexdigest() == digest, "CHILLER_RANGE")
            yield buf
    else:
        with _regular(path, _CHILLER_SIZE).open("rb") as buf:
            h = hashlib.md5(usedforsecurity=False)
            for chunk in iter(lambda: buf.read(1 << 20), b""):
                h.update(chunk)
            _check(h.hexdigest() == "d2d680d14a9c39331e5f6ec38432a832", "CHILLER_ZIP")
            buf.seek(0)
            yield buf


def _chiller(path):
    x = np.empty((_CHILLER_ROWS, len(_CHILLER)))
    start = datetime(2018, 1, 1, 1, 0, 0)
    with _chiller_file(path) as buf, ZipFile(buf) as z, z.open(_CHILLER_MEMBER) as stream:
        with io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(_lines(f), strict=True, quoting=csv.QUOTE_NONE)
            header = next(reader, [])
            _check(len(header) == len(set(header)) == 78 and header[0] == "Datetime"
                   and set(_CHILLER) <= set(header), "CHILLER_HEADER")
            cols = [header.index(k) for k in _CHILLER]
            n = 0
            for row in islice(reader, len(x)):
                _check(len(row) == len(header) and row[0] == str(start + timedelta(minutes=n)), "CHILLER_TIME")
                x[n] = [row[j] for j in cols]
                n += 1
            _check(n == len(x) and np.isfinite(x).all(), "CHILLER")
    cut = len(x)*3//5
    units = ["GPM", "°F", "°F", "W", "inH2O", "inH2O", "°F", "°F"] + ["0–1"]*7
    return (_CHILLER.copy(), units, x, np.zeros(len(x), dtype=np.int64), cut,
            f"仅冷水机组正常仿真 ChillerPlant.csv 的前 {cut} 行。含冷负荷用于检查派生关系，不含故障场景。")


def _motor(path):
    # One complete session, without fabricating an inter-session clock.
    with ZipFile(_regular(path, 256 << 20)) as z:
        _check(z.namelist() == ["measures_v2.csv"] and z.infolist()[0].file_size == _MOTOR_BYTES,
               "MOTOR_ZIP")
        with z.open("measures_v2.csv") as stream:
            _check(hashlib.file_digest(stream, "sha256").hexdigest() == _MOTOR_SHA256, "MOTOR_VERSION")
        with z.open("measures_v2.csv") as stream, io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as f:
            x = np.empty((_MOTOR_ROWS, len(_MOTOR)))
            rows = _rows(f, [*_MOTOR, "profile_id"])
            n = 0
            for row in rows:
                if row[-1] != "17":
                    break
                _check(n < len(x), "MOTOR_PROFILE")
                x[n] = row[:-1]
                n += 1
            _check(n == len(x) and np.isfinite(x).all(), "MOTOR_PROFILE")
    units = ["V", "℃", "℃", "V", "℃", "rpm", "A", "A", "℃", "℃", "℃", "N·m"]
    cut = len(x)*3//5
    return (_MOTOR.copy(), units, x, np.zeros(len(x), dtype=np.int64), cut,
            f"仅电机会话 17 的前 {cut} 行。无时间戳，2 Hz 来自数据卡。会话编号未作为测量，未检验跨电机迁移。")


def samples(folder, key, *, motor_zip=None, chiller_zip=None):
    """Return a bounded sample and training cut. Missing optional paths only skip when omitted."""
    base = Path(folder) / "samples"
    try:
        if key == "metro":
            return _metro(base / "metro")
        if key == "hydraulic":
            return _hydraulic(base / "hydraulic" / "measurements.csv")
        if key == "wind":
            return _wind(base / "wind" / "WT1.csv")
        if key == "motor":
            return _motor(Path(motor_zip)) if motor_zip is not None else None
        if key == "chiller":
            return _chiller(Path(chiller_zip)) if chiller_zip is not None else None
        raise ValueError("MECHANISM_SAMPLES_UNKNOWN")
    except (BadZipFile, csv.Error, UnicodeError) as exc:
        raise ValueError("MECHANISM_SAMPLES_FORMAT") from exc
