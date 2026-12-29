"""Validate a P5 TRAIN-only exchanger export, without fitting or opening held outcomes."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re

import numpy as np


_UNITS = dict(T_in="degC", T_out="degC", delta="K", backup="degC", run="1")
_IDS = ("role", "physical_id", "group_id", "cycle_id")
CYCLES = (*_IDS, "start_utc", "decision_utc", "label", "onset_utc",
          "label_method", "reference_id", "confirmed_utc")
SIGNALS = (*_IDS, "timestamp_utc", "available_utc", *_UNITS)
_BLANK = dict(schema="phm.autogen.thermal-field.v1", role="TRAIN", hz=1, units=_UNITS,
              observation_source="", label_source="", delta_kind="", as_of_utc="",
              devices=[dict(physical_id="", group_id="", delta_sensor_id="") for _ in range(2)],
              sha256={"cycles.csv": "", "signals.csv": ""})
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def template(root):
    """Create empty templates without overwriting an existing directory."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    (root / "manifest.json").write_text(json.dumps(_BLANK, indent=2) + "\n", encoding="utf-8")
    for file, columns in (("signals.csv", SIGNALS), ("cycles.csv", CYCLES)):
        (root / file).write_text(",".join(columns) + "\n", encoding="utf-8")


def _require(ok, reason):
    if not ok:
        raise ValueError("THERMAL_FIELD_" + reason)


def _file(path, limit_mb=32):
    _require(path.is_file() and not any(p.is_symlink() for p in (path, *path.absolute().parents)),
             "FILE:" + path.name)
    limit = limit_mb * 1024**2
    with path.open("rb") as f:
        raw = f.read(limit + 1)
    _require(0 < len(raw) <= limit, "SIZE:" + path.name)
    return raw


def _obj(pairs):
    obj = dict(pairs)
    _require(len(pairs) == len(obj), "DUPLICATE_JSON_KEY")
    return obj


def _id(value):
    return isinstance(value, str) and _IDENTIFIER.fullmatch(value) is not None


def _time(value):
    _require(isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", value),
             "UTC_TIMESTAMP")
    return datetime.fromisoformat(value)


def _metadata(card):
    _require(isinstance(card, dict) and card.keys() == _BLANK.keys()
             and card["schema"] == _BLANK["schema"], "MANIFEST")
    _require(card["role"] == "TRAIN", "ROLE")
    _require(type(card["hz"]) is int and card["hz"] == 1 and card["units"] == _UNITS, "CHANNEL")
    _require(card["delta_kind"] == "independent_sensor", "SENSOR")
    obs, labels = card["observation_source"], card["label_source"]
    _require(_id(obs) and _id(labels) and obs.lower() != labels.lower(), "SOURCE")
    files = card["sha256"]
    _require(isinstance(files, dict) and files.keys() == _BLANK["sha256"].keys(), "SHA256")
    devices = card["devices"]
    _require(isinstance(devices, list) and len(devices) >= 2, "DEVICES")
    keys = _BLANK["devices"][0].keys()
    _require(all(isinstance(d, dict) and d.keys() == keys and all(map(_id, d.values()))
                 for d in devices), "IDENTITY")
    for key in keys:
        _require(len({d[key].lower() for d in devices}) == len(devices), "IDENTITY")
    return {d["physical_id"]: d["group_id"] for d in devices}, _time(card["as_of_utc"])


def _rows(root, card, name, columns, devices):
    # Hash the same bytes that are parsed. The manifest cannot redirect file paths.
    raw = _file(root / name)
    _require(sha256(raw).hexdigest() == card["sha256"][name], "SHA256:" + name)
    reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    _require(next(reader, None) == list(columns), "HEADER:" + name)
    for values in reader:
        where = f":{name}:{reader.line_num}"
        _require(len(values) == len(columns), "COLUMNS" + where)
        row = dict(zip(columns, values))
        _require(row["role"] == "TRAIN", "ROLE" + where)
        pid, cid = row["physical_id"], row["cycle_id"]
        _require(devices.get(pid) == row["group_id"] and _id(cid), "IDENTITY" + where)
        yield (pid, cid), row, where


def _cycles(rows, cutoff):
    cycles, seen, references = {}, set(), set()
    for key, row, where in rows:
        index = (key[0], key[1].lower())
        _require(index not in seen, "DUPLICATE_CYCLE" + where)
        seen.add(index)
        ref = row["reference_id"]
        _require(_id(ref) and ref.lower() not in references, "REFERENCE" + where)
        references.add(ref.lower())
        _require(row["label_method"] in ("independent_reference", "metrology_review")
                 and row["label"] in ("0", "1") and bool(row["onset_utc"]) == (row["label"] == "1"),
                 "LABEL" + where)
        start, decision = _time(row["start_utc"]), _time(row["decision_utc"])
        _require(decision - start >= timedelta(seconds=15)
                 and decision <= _time(row["confirmed_utc"]) <= cutoff, "LABEL_TIME" + where)
        onset = _time(row["onset_utc"]) - start if row["onset_utc"] else None
        cycles[key] = (start, decision, int(row["label"]), onset)

    previous = {}
    ordered = sorted(cycles, key=lambda key: (key[0], cycles[key][0]))
    for key in ordered:
        pid = key[0]
        start = cycles[key][0]
        _require(pid not in previous or start - previous[pid] >= timedelta(seconds=16),
                 "OVERLAP:" + pid)
        previous[pid] = start
    return {k: cycles[k] for k in ordered}


def _signals(rows, cycles):
    signals = {k: {} for k in cycles}
    for key, row, where in rows:
        _require(key in cycles, "UNKNOWN_CYCLE" + where)
        start, decision, _, _ = cycles[key]
        t = _time(row["timestamp_utc"])
        index = int((t - start).total_seconds())
        _require(0 <= index < 16 and index not in signals[key], "SAMPLE" + where)
        _require(t <= _time(row["available_utc"]) <= decision, "ARRIVAL" + where)
        _require(all(_NUMBER.fullmatch(row[c]) for c in _UNITS), "NUMERIC" + where)
        values = [float(row[c]) for c in _UNITS]
        _require(all(abs(v) <= float(np.finfo(np.float32).max) for v in values), "NUMERIC" + where)
        _require(values[-1] in (0, 1), "RUN" + where)
        _require(values[0] == values[3], "BACKUP" + where)
        signals[key][index] = values
    return signals


def _collect(devices, cycles, signals):
    batches = {pid: [] for pid in devices}
    seen = set()
    for key, (_, _, label, onset) in cycles.items():
        pid, cid = key
        rows = signals[key]
        _require(len(rows) == 16, f"SAMPLE:{pid}:{cid}")
        x = np.array([rows[i] for i in range(16)], dtype=np.float32)
        active = np.flatnonzero(x[:, -1])
        _require(10 <= len(active) <= 13 and np.all(np.diff(active) == 1), f"RUN:{pid}:{cid}")
        if label:
            _require(5 <= onset.total_seconds() - active[0] <= 7, f"ONSET:{pid}:{cid}")
        x[x == 0] = 0  # Normalize signed zeros before fingerprinting model inputs.
        fingerprint = sha256(x.astype("<f4", copy=False).tobytes()).digest()
        _require(fingerprint not in seen, f"DUPLICATE_WAVEFORM:{pid}:{cid}")
        seen.add(fingerprint)
        batches[pid].append((x, label))
    groups = {}
    for pid, batch in batches.items():
        y = np.array([v for _, v in batch], dtype=np.int64)
        _require((y == 0).sum() >= 8 and (y == 1).any(), "SUPPORT:" + pid)
        x = np.stack([z for z, _ in batch])
        # A declared independent sensor cannot be established by a column name.
        # Flag arithmetic copies even if faults were injected into positive cycles.
        healthy = x[y == 0].astype(np.float64)
        active = healthy[healthy[..., -1] == 1]
        _require(not np.allclose(active[:, 0] - active[:, 1], active[:, 2], rtol=0, atol=1e-5),
                 "DERIVED_DELTA:" + pid)
        groups[pid] = (x, y)
    return groups


def _load(root, expected_sha256):
    root = Path(root)
    raw = _file(root / "manifest.json", 1)
    anchor = sha256(raw).hexdigest()
    _require(expected_sha256 is None or expected_sha256 == anchor, "ANCHOR")
    card = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_obj)
    devices, cutoff = _metadata(card)
    cycles = _cycles(_rows(root, card, "cycles.csv", CYCLES, devices), cutoff)
    signals = _signals(_rows(root, card, "signals.csv", SIGNALS, devices), cycles)
    return _collect(devices, cycles, signals), anchor


def load_train(root: str | Path, expected_sha256: str | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return raw float32 windows and separate int64 labels, sorted by time per physical device."""
    return _load(root, expected_sha256)[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--template", type=Path)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args(argv)
    if args.template is not None:
        if args.root or args.expected_sha256 is not None:
            parser.error("--template takes only a new output location")
        template(args.template)
        return
    if not args.root:
        parser.error("a TRAIN directory or --template is required")
    try:
        groups, anchor = _load(args.root, args.expected_sha256)
    except (ValueError, OSError, csv.Error, RecursionError) as exc:
        parser.exit(2, f"TRAIN 数据预检未通过。{exc}\n")
    summary = dict(role="TRAIN", manifest_sha256=anchor, devices=len(groups),
                   cycles=sum(len(y) for _, y in groups.values()),
                   healthy=sum(int((y == 0).sum()) for _, y in groups.values()),
                   training_performed=False, production_approved=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
