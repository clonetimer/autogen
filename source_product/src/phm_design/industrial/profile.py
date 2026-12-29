"""Bind calibration evidence to a TRAIN design, separately from inference."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy

from ..industrial_contracts.contracts import HASH, _fingerprint, validate_calibration_dataset
from .calibration import assess, fit_cutoff, fit_scorer
from .telemetry import MAX_WINDOWS, load_records, require

SCHEMA = "phm.autogen.calibration-profile.v1"


def context(card, temporal):
    return (card["physical_id"] if temporal else None, card["environment_id"])


def _check_manifest(monitor, manifest):
    require(monitor._trial["validation_target"] != "unseen_environment",
            "CALIBRATION_NEEDS_KNOWN_ENVIRONMENT")
    validate_calibration_dataset(manifest, monitor._equipment, monitor._trial)
    source = [r for r in manifest["records"] if r["role"] == "TRAIN"]
    require(_fingerprint({**manifest, "records": source}) == _fingerprint(monitor._train),
            "CALIBRATION_TRAIN_MISMATCH")
    rows = [r for r in manifest["records"] if r["role"] == "CALIBRATION"]
    require(len(rows) <= MAX_WINDOWS, "CALIBRATION_SIZE")
    require(all(r["label"] == monitor._trial["healthy_label"] for r in rows),
            "CALIBRATION_CONFIRMED_HEALTHY_REQUIRED")
    require(all(context(r, monitor._temporal) in monitor._references for r in rows),
            "CALIBRATION_NO_TRAIN_REFERENCE")
    return rows


def _scorers(monitor, method):
    require(method in ("knn", "peak_z"), "CALIBRATION_METHOD")
    return {key: fit_scorer(rows, monitor._policy["scale_floor"], method)
            for key, rows in monitor._healthy_features.items()}


def _assemble(monitor, records, signals, scores, alpha, method):
    """Rebuild every cutoff from per-record evidence, including abstentions."""
    unit = "session_id" if monitor._temporal else "physical_id"
    ids = {r["record_id"] for r in records}
    require(isinstance(signals, dict) and set(signals) == ids
            and all(isinstance(h, str) and HASH.fullmatch(h) for h in signals.values())
            and len(set(signals.values())) == len(records)
            and monitor._train_signals.isdisjoint(signals.values()),
            "CALIBRATION_DUPLICATE_SIGNAL")
    require(isinstance(scores, dict) and set(scores) == ids, "CALIBRATION_SCORE_IDS")
    # Validate all individual scores before any reduction can mask a bad value.
    fit_cutoff(list(scores.values()), alpha)
    maxima = defaultdict(dict)
    for r in records:
        group = maxima[context(r, monitor._temporal)]
        group[r[unit]] = max(group.get(r[unit], 0.), scores[r["record_id"]])
    cutoffs = {key: fit_cutoff(list(maxima[key].values()), alpha)
               for key in sorted(monitor._references)}
    groups = [{"context": list(key), **{k: v for k, v in cut.items() if k != "sorted_scores"}}
              for key, cut in cutoffs.items()]
    body = {
        "schema": SCHEMA, "design_sha256": monitor._receipt["design_sha256"],
        "method": method, "alpha": alpha, "unit": unit, "aggregation": "MAX_PER_UNIT",
        "groups": groups, "records": records, "signal_sha256": signals, "scores": scores,
    }
    return {**body, "calibration_sha256": _fingerprint(body)}, cutoffs


class Calibration:
    """Read-only by convention; only copy-out access to the JSON artifact."""

    def __init__(self, artifact, cutoffs, scorers):
        self.artifact = artifact
        self._cutoffs = cutoffs
        self._scorers = scorers

    @property
    def summary(self):
        return {k: deepcopy(v) for k, v in self.artifact.items()
                if k not in ("records", "signal_sha256", "scores")}

    @classmethod
    def fit(cls, monitor, manifest, directory, method, alpha):
        manifest = deepcopy(manifest)
        rows = _check_manifest(monitor, manifest)
        fit_cutoff([], alpha)
        scorers = _scorers(monitor, method)
        data = load_records(directory, rows, **monitor._params)
        signals = {rid: w.signal_sha256 for rid, w in data.items()}
        require(monitor._train_signals.isdisjoint(signals.values()),
                "CALIBRATION_DUPLICATE_SIGNAL")
        buckets = defaultdict(list)
        for r in rows:
            buckets[context(r, monitor._temporal)].append(r["record_id"])
        scores = {}
        for key, ids in buckets.items():
            values = scorers[key]([data[rid].features for rid in ids])
            scores.update(zip(ids, values, strict=True))
        profile, cutoffs = _assemble(monitor, rows, signals, scores, alpha, method)
        return cls(profile, cutoffs, scorers)

    @classmethod
    def restore(cls, monitor, profile, expected):
        """Require a separately archived hash. Never execute a serialized estimator."""
        p = deepcopy(profile)
        require(isinstance(p, dict) and set(p) == {
            "schema", "design_sha256", "method", "alpha", "unit", "aggregation", "groups",
            "records", "signal_sha256", "scores", "calibration_sha256",
        } and p["schema"] == SCHEMA, "CALIBRATION_PROFILE_FORMAT")
        require(isinstance(expected, str) and HASH.fullmatch(expected)
                and p["calibration_sha256"] == expected
                and _fingerprint({k: v for k, v in p.items() if k != "calibration_sha256"}) == expected,
                "CALIBRATION_DIGEST_MISMATCH")
        require(p["design_sha256"] == monitor._receipt["design_sha256"],
                "CALIBRATION_DESIGN_MISMATCH")
        require(isinstance(p["records"], list) and all(
            isinstance(r, dict) and r.get("role") == "CALIBRATION" for r in p["records"]),
            "CALIBRATION_RECORDS")
        manifest = {**monitor._train, "records": monitor._train["records"] + p["records"]}
        rows = _check_manifest(monitor, manifest)
        rebuilt, cuts = _assemble(monitor, rows, p["signal_sha256"], p["scores"],
                                  p["alpha"], p["method"])
        require(rebuilt["calibration_sha256"] == expected, "CALIBRATION_PROFILE_INCONSISTENT")
        return cls(rebuilt, cuts, _scorers(monitor, p["method"]))

    def evaluate(self, key, windows):
        if key not in self._cutoffs:
            return [dict(status="ABSTAIN", n=0, p_value=None, score=None,
                         threshold=None, alarm=None, watch=None, clear=None) for _ in windows]
        scores = self._scorers[key]([w.features for w in windows])
        return [assess(self._cutoffs[key], s) for s in scores]
