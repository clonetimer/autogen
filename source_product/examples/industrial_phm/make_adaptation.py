"""Synthetic pump adaptation with separate, earlier unlabeled target sessions.

The same high-load gain applies to all roles, including subsequent recordings.
Changing it leaves phases, sampling, labels and all rated signals untouched.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path
import random
import shutil

if __package__:
    from .make_transfer import (
        DAY, EQUIPMENT, FAULT, POLICY, _balanced, _cards, _read, _replay, _signal, _write, utc,
    )
else:
    from make_transfer import (
        DAY, EQUIPMENT, FAULT, POLICY, _balanced, _cards, _read, _replay, _signal, _write, utc,
    )


def _apply_gain(path, mode, gain, digest):
    """Scale the measured channel after synthesis, independent of hidden state."""
    if mode != "high_load" or gain == 1:
        return digest
    with path.open(encoding="utf-8", newline="") as stream:
        header, *rows = csv.reader(stream)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows((t, f"{float(value) * gain:.12g}") for t, value in rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _series(folder, asset, mode, start, windows, gain, *, role=None, invert=False):
    # Use neutral names and a fresh deterministic order for every session.
    random.Random(f"adaptation:{asset}:{start}").shuffle(windows)
    session = f"s_{asset}_{start}"
    for i, window in enumerate(windows):
        rid = f"{session}_{i:02d}"
        path = folder / f"{rid}.csv"
        digest = _signal(path, start + i, mode, [window])
        row = {
            "record_id": rid, "physical_id": asset, "environment_id": mode,
            "session_id": session, "start_utc": utc(start + i), "end_utc": utc(start + i + 1),
            "source_sha256": _apply_gain(path, mode, gain, digest),
        }
        if role is not None:
            row.update(role=role, label=FAULT if bool(window[0]) != invert else "NORMAL")
        yield row


def _snapshot(root, previous, day, assets, gain):
    root.mkdir()
    _cards(root)
    (root / "validation").mkdir()
    if previous is None:
        (root / "train").mkdir()
        (root / "calibration").mkdir()
        dataset = {
            "schema": "phm.autogen.dataset.v1", "dataset_id": "pump_adaptation_fixture",
            "equipment_id": EQUIPMENT, "origin": "synthetic", "license": "synthetic_example_only",
            "records": [], "split_protocol": {"mode": "physical_group", "embargo_seconds": 0},
        }
        cal = []
    else:
        for folder in ("train", "calibration"):
            shutil.copytree(previous / folder, root / folder)
        dataset = _read(previous / "train.json")
        cal = _read(previous / "calibration.json")["records"][len(dataset["records"]):]
        sidecar = root.with_name(root.name + "-unlabeled")
        (sidecar / "unlabeled").mkdir(parents=True)
        records = []
        for asset in assets:
            records.extend(_series(sidecar / "unlabeled", asset, "high_load",
                                   (day - 1) * DAY + len(records), _balanced(4), gain))
        _write(sidecar / "unlabeled.json", {
            "schema": "phm.autogen.unlabeled.v1", "equipment_id": EQUIPMENT, "records": records,
        })

    train = dataset["records"]
    mode = "rated" if previous is None else "high_load"
    bad = root.name == "bad"
    blocks = 1 if root.name == "next" else 3
    for asset in assets:
        train.extend(_series(root / "train", asset, mode, day * DAY + len(train),
                             _balanced(blocks, corrupt=bad), gain, role="TRAIN", invert=bad))
    if not bad:
        for i in range(20):
            offset = 0.001 + (i % 5) * 0.0008
            cal.extend(_series(root / "calibration", f"ref_{day}_{i}", mode,
                               (day + 1) * DAY + len(cal), [(0, -offset), (0, offset)], gain,
                               role="CALIBRATION"))
    held = []
    for regime in sorted({r["environment_id"] for r in train}):
        for i in range(3):
            held.extend(_series(root / "validation", f"check_{day}_{regime}_{i}", regime,
                                (day + 2) * DAY + len(held), _balanced(3), gain, role="VALIDATION"))
    _write(root / "train.json", dataset)
    _write(root / "calibration.json", {**dataset, "records": train + cal})
    _write(root / "audit.json", {**dataset, "records": train + held})

    _replay(root, (day + 3) * DAY, assets[0], mode)
    run = _read(root / "run.json")
    digest = _apply_gain(root / "observations.csv", mode, gain, run["source_sha256"])
    for name in ("run.json", "event-truth.json"):
        _write(root / name, {**_read(root / name), "source_sha256": digest})


def make_adaptation(out: Path, *, gain=0.5):
    """Create three append-only projects with a controlled target sensor gain."""
    if type(gain) not in (int, float) or not 0 < gain <= 1e11 or not math.isfinite(gain):
        raise ValueError("Expected a positive gain within the telemetry range")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    _write(out / "policy.json", POLICY)
    previous = None
    for name, day, ids in (("base", 30, range(1, 5)), ("next", 35, range(5, 8)),
                           ("bad", 40, range(8, 11))):
        _snapshot(out / name, previous, day, [f"adapt_{i:02d}" for i in ids], gain)
        previous = out / name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gain", type=float, default=0.5, help="High-load sensor gain")
    args = parser.parse_args()
    try:
        make_adaptation(args.out, gain=args.gain)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
