"""Strict intake of earlier, unlabeled sessions on the new TRAIN devices."""
from __future__ import annotations

from collections import Counter
from itertools import chain
from pathlib import Path

from ..industrial_contracts.contracts import HASH, IDENT, _fingerprint
from ..industrial_contracts.json_io import read_json
from .telemetry import MAX_WINDOWS, load_records, require, utc


_IDS = ("record_id", "physical_id", "environment_id", "session_id")
_FIELDS = {*_IDS, "start_utc", "end_utc", "source_sha256"}


def _targets(new_devices):
    """Bind only to verified incoming TRAIN metadata. No labels are needed."""
    require(isinstance(new_devices, list) and 0 < len(new_devices) <= MAX_WINDOWS,
            "UNLABELED_TRAIN_REQUIRED")
    first, environments = {}, set()
    for row in new_devices:
        require(isinstance(row, dict) and row.get("role") == "TRAIN"
                and _FIELDS <= row.keys()
                and all(type(row[k]) is str and IDENT.fullmatch(row[k]) for k in _IDS)
                and type(row["source_sha256"]) is str and HASH.fullmatch(row["source_sha256"]),
                "UNLABELED_TRAIN_REQUIRED")
        device = row["physical_id"]
        environments.add(row["environment_id"])
        start = utc(row["start_utc"])
        first[device] = min(start, first.get(device, start))
    require(len(environments) == 1, "UNLABELED_SINGLE_ENVIRONMENT_REQUIRED")
    return first, environments.pop()


def _check_history(rows, history):
    """Historical applications include rejected and rolled-back versions."""
    ids = {r["record_id"] for r in rows}
    require(len(ids) == len(rows), "UNLABELED_DUPLICATE_ID")
    digests = {r["source_sha256"] for r in rows}
    sessions = {(r["physical_id"], r["session_id"]) for r in rows}
    for past in history:
        require(past["record_id"] not in ids and past["source_sha256"] not in digests,
                "UNLABELED_RECORD_REUSED")
        require((past["physical_id"], past["session_id"]) not in sessions,
                "UNLABELED_SESSION_REUSED")


def check_sessions(rows, new_devices, history=()):
    """Check time and device eligibility without loading evaluation roles."""
    first, environment = _targets(new_devices)
    require(isinstance(rows, list) and 0 < len(rows) <= MAX_WINDOWS, "UNLABELED_RECORDS")
    counts = Counter()
    for row in rows:
        require(isinstance(row, dict) and set(row) == _FIELDS, "UNLABELED_FIELDS")
        require(all(type(row[k]) is str and IDENT.fullmatch(row[k]) for k in _IDS),
                "UNLABELED_IDENTIFIER")
        require(type(row["source_sha256"]) is str and HASH.fullmatch(row["source_sha256"]),
                "UNLABELED_SOURCE_SHA256")
        device = row["physical_id"]
        require(device in first and row["environment_id"] == environment,
                "UNLABELED_TARGET_MISMATCH")
        require(utc(row["start_utc"]) < utc(row["end_utc"]) <= first[device],
                "UNLABELED_MUST_PRECEDE_TRAIN")
        counts[device] += 1
    require(set(counts) == set(first) and min(counts.values()) >= 2,
            "UNLABELED_WINDOWS_PER_DEVICE")
    _check_history(rows, chain(new_devices, history))
    return environment, counts


def load_unlabeled(directory, monitor, new_devices, *, history=(), excluded_signals=()):
    """Return label-free rows, raw windows keyed by record ID and a digest receipt.

    new_devices is the list of newly added TRAIN rows, not just their physical
    IDs. The registry supplies historical and current protected records and
    checks the independent assessment after the model has been fixed.
    """
    root = Path(directory)
    path = root / "unlabeled.json"
    signals = root / "unlabeled"
    require(not path.is_symlink() and path.is_file() and not signals.is_symlink()
            and signals.is_dir(), "UNLABELED_INPUT_PATH")
    manifest = read_json(path)
    require(isinstance(manifest, dict) and set(manifest) == {"schema", "equipment_id", "records"}
            and manifest["schema"] == "phm.autogen.unlabeled.v1", "UNLABELED_MANIFEST")
    require(manifest["equipment_id"] == monitor._equipment["equipment_id"],
            "UNLABELED_EQUIPMENT_MISMATCH")

    rows = manifest["records"]
    environment, counts = check_sessions(rows, new_devices, history)

    windows = load_records(signals, rows, **monitor._params)
    digests = {rid: w.signal_sha256 for rid, w in windows.items()}
    require(set(digests.values()).isdisjoint(excluded_signals), "UNLABELED_SIGNAL_REUSED")
    values = {rid: w.values for rid, w in windows.items()}
    waves = {rid: _fingerprint(x) for rid, x in values.items()}
    require(len(set(waves.values())) == len(rows), "UNLABELED_DUPLICATE_WAVEFORM")
    receipt = {
        "schema": "phm.autogen.unlabeled-intake.v1",
        "environment_id": environment, "windows": len(rows),
        "devices": sorted(counts), "device_counts": dict(sorted(counts.items())),
        "manifest_sha256": _fingerprint(manifest),
        "signal_sha256": digests, "wave_sha256": waves,
    }
    return rows, values, receipt
