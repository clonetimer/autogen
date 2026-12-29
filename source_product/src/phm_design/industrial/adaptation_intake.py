"""Keep auxiliary sessions disjoint across versions without retaining raw windows."""
from __future__ import annotations

from itertools import chain

from ..industrial_contracts.contracts import _fingerprint
from . import _store as store
from .telemetry import require
from .unlabeled import _check_history, load_unlabeled


def protect_auxiliary(batch, rows, signals, waves):
    """Check a current role against earlier auxiliary sessions, including time shifts."""
    if batch is not None:
        _check_history(batch["records"], rows)
        receipt = batch["receipt"]
        require(set(receipt["signal_sha256"].values()).isdisjoint(signals),
                "UNLABELED_SIGNAL_REUSED")
        require(set(receipt["wave_sha256"].values()).isdisjoint(waves),
                "UNLABELED_WAVEFORM_REUSED")


def enrollment(db, directory, incumbent, cards, new_devices, signals, waves):
    """Only new TRAIN devices are eligible for one per-environment proposal."""
    added = set(new_devices)
    train = [r for r in cards["train"]["records"] if r["physical_id"] in added]
    modes = {r["environment_id"] for r in train}
    require(len(modes) == 1, "ADAPTATION_SINGLE_ENVIRONMENT")
    mode, = modes
    existing = incumbent._routes or {"fallback": incumbent._network, "overrides": {}}
    parent = existing["overrides"].get(mode, existing["fallback"])
    state = dict(parent=parent, new_devices=new_devices, routes={**existing, "target": mode})
    if directory is None:
        return state, None

    past = list(cards["calibration"]["records"])
    excluded, protected = set(signals.values()), set(waves)
    for _, doc in store.versions(db):
        batch = doc.get("auxiliary")
        past.extend(chain(doc["held"], doc["cards"]["calibration"]["records"]))
        excluded.update(doc["held_signals"])
        excluded.update(doc["source_signals"].values())
        protected.update(doc.get("protected_waves", []))
        if batch:
            past.extend(batch["records"])
            excluded.update(batch["receipt"]["signal_sha256"].values())
            protected.update(batch["receipt"]["wave_sha256"].values())
    evidence = load_unlabeled(directory, incumbent, train, history=past, excluded_signals=excluded)
    records, _, receipt = evidence
    require(set(receipt["wave_sha256"].values()).isdisjoint(protected),
            "UNLABELED_WAVEFORM_REUSED")
    return {**state, "unlabeled": evidence}, {"records": records, "receipt": receipt}


def check_snapshot(doc):
    """Tie the session index to the selected study. Restore uses numeric tensors only."""
    study = doc["report"]["neural"]["study"]
    batch = doc.get("auxiliary")
    require(bool(batch) == ("unlabeled" in study), "UNLABELED_SNAPSHOT")
    if batch:
        expected = {"schema": "phm.autogen.unlabeled.v1",
                    "equipment_id": doc["cards"]["equipment"]["equipment_id"],
                    "records": batch["records"]}
        require(batch["receipt"] == study["unlabeled"]
                and batch["receipt"]["manifest_sha256"] == _fingerprint(expected)
                and batch["receipt"]["environment_id"] == doc["routes"]["target"],
                "UNLABELED_SNAPSHOT")
