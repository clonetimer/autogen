"""Fit from a TRAIN-only project, then replay one independent acquisition at a time."""
from __future__ import annotations

from collections import defaultdict
from copy import copy, deepcopy
from pathlib import Path

from ..industrial_contracts import compile_source_plan
from ..industrial_contracts.contracts import _fingerprint
from ..industrial_contracts.design_engine import MAX_SOURCE_FITS
from .health import Alarm, fit_reference, score_health
from .health_bridge import fit_native_reference
from .localization import localize
from .profile import Calibration, context as _context
from .selection import fit_diagnosis
from .telemetry import (
    check_run_card, load_records, read_windows, require, utc, validate_monitor,
)


def _stamp(value):
    return value.isoformat().replace("+00:00", "Z")


def _admit_run(train, trial, run, first):
    """Apply R93's holdout boundaries to a run with no labels or role column."""
    source = train["records"]
    same = [r for r in source if r["physical_id"] == run["physical_id"]]
    require(all(r["source_sha256"] != run["source_sha256"] for r in source),
            "TRAINING_BYTES_REUSED")
    require(all(r["session_id"] != run["session_id"] for r in same),
            "TRAINING_SESSION_REUSED")
    if train["split_protocol"]["mode"] == "temporal_forward":
        require(same, "UNSEEN_TEMPORAL_ASSET")
        end = max(utc(r["end_utc"]) for r in same)
        require((first - end).total_seconds() >= train["split_protocol"]["embargo_seconds"],
                "EMBARGO_OR_TIME_REWIND")
    else:
        require(not same, "TRAINING_DEVICE_REUSED")
        if trial["validation_target"] == "unseen_environment":
            require(all(r["environment_id"] != run["environment_id"] for r in source),
                    "TRAINING_ENVIRONMENT_REUSED")


class Monitor:
    """In-memory model. Each replay starts a new session with no carried alarm."""

    def __init__(self, equipment, train, trial, policy, directory, *, backend="sklearn",
                 localization="builtin", covariance=False, fault_sensitive=False,
                 _waveform=None):
        equipment, train, trial, policy = deepcopy((equipment, train, trial, policy))
        plan = compile_source_plan(equipment, train, trial)
        hz, units = validate_monitor(equipment, trial, policy)
        require(localization in ("builtin", "dor") and type(covariance) is bool
                and (backend in ("sklearn", "torch_like") if _waveform is None
                     else backend == "torch"), "INVALID_BACKEND")
        require(type(fault_sensitive) is bool, "INVALID_DIAGNOSIS_GOAL")
        self._equipment, self._train, self._trial = equipment, train, trial
        self._policy, self._units = policy, units
        self._localization = localization
        self._channels = trial["input_channels"]
        self._params = dict(time_field=equipment["time_field"], channels=self._channels,
                            policy=policy, hz=hz)
        self._temporal = train["split_protocol"]["mode"] == "temporal_forward"
        self._supervised = trial["task_type"] == "classification"
        self._network = self._neural = self._controls = self._routes = None
        if _waveform is not None:
            require(self._supervised and len(trial["labels"]) == 2
                    and train["split_protocol"]["mode"] == "physical_group"
                    and trial["validation_target"] == "unseen_physical_device",
                    "NEURAL_REQUIRES_BINARY_PHYSICAL_HOLDOUT")
        records = train["records"]
        if not self._supervised:
            require(all(r["label"] == trial["healthy_label"] for r in records),
                    "CONFIRMED_HEALTHY_TRAIN_REQUIRED")
        data = load_records(directory, records, **self._params)
        # TRAIN only. Grouped health selection must refit references inside each fold.
        self._training_features = {rid: w.features for rid, w in data.items()}
        groups = defaultdict(list)
        for row in records:
            groups[_context(row, self._temporal)].append(row)
        self._calibration = None
        self._protected = train
        self._healthy_features = {}
        self._references = {}
        self._native = {}
        self._train_digests = {rid: w.signal_sha256 for rid, w in data.items()}
        self._train_signals = set(self._train_digests.values())
        self._protected_signals = self._train_signals
        self._predictors = {}
        training = []
        # Binary supervised pipelines share the declared TRAIN population and
        # evaluate on R96 grouped folds. Normal-only models stay context-local.
        partitions = {None: records} if self._supervised else groups
        require(len(partitions) <= MAX_SOURCE_FITS, "TOO_MANY_MODEL_PARTITIONS")
        for key, subset in partitions.items():
            if _waveform is not None:
                from .waveform import waveform_model

                predictor, receipt, self._network, self._neural, self._controls = (
                    waveform_model(records, data, trial, **_waveform))
                self._routes = predictor.routes
            else:
                features = [dict(record_id=r["record_id"],
                                 observations=data[r["record_id"]].features) for r in subset]
                predictor, receipt = fit_diagnosis(
                    equipment, {**train, "records": subset}, trial, features, backend=backend,
                    fault_sensitive=fault_sensitive)
            self._predictors[key] = predictor
            training.append({"context": list(key) if key else None, **receipt})
        refs = []
        for key, subset in groups.items():
            healthy = [r for r in subset if r["label"] == trial["healthy_label"]]
            windows = [data[r["record_id"]] for r in healthy]
            eligible = len(windows) >= 3 and (
                self._temporal or len({r["physical_id"] for r in healthy}) >= 2)
            if eligible:
                self._healthy_features[key] = [w.features for w in windows]
                self._references[key] = fit_reference(
                    self._healthy_features[key], policy["scale_floor"])
                if covariance:
                    self._native[key] = fit_native_reference(
                        [w.values for w in windows], channels=self._channels,
                        units=[units[c] for c in self._channels], sampling_hz=hz)
            refs.append({"context": list(key), "confirmed_healthy_records": len(healthy),
                         "reference": self._references.get(key)})
        self._receipt = {
            "schema": "phm.autogen.industrial-fit.v1",
            "equipment_id": equipment["equipment_id"], "origin": train["origin"],
            "equipment_sha256": plan["equipment_sha256"],
            "trial_sha256": plan["trial_sha256"],
            "train_sha256": plan["dataset_train_sha256"],
            "monitor_sha256": _fingerprint(policy), "policy": policy,
            "channel_order": self._channels, "units": units, "sampling_hz": hz,
            "verified_train_csv_count": len(records),
            "physical_identity_authenticated": False,
            "models": training, "health_references": refs,
            "total_estimator_fit_calls": sum(r["actual_fit_calls"] for r in training),
            "localization_backend": localization, "torch_like_health_requested": covariance,
            "covariance_reference_fit_calls": len(self._native),
            "production_approved": False, "control_actions_enabled": False,
            "rul": {"status": "UNSUPPORTED", "reason": "NO_FAILURE_OR_CENSORING_CONTRACT"},
        }

        # Stable replay key excludes observed wall times. It binds the design,
        # provider, original bytes and any selected waveform artifact digest.
        self._receipt["design_sha256"] = _fingerprint({
            "schema": "phm.autogen.industrial-design.v1",
            "source": plan, "policy": policy, "references": refs,
            **({"fault_sensitive": True, "objectives": [
                r.get("selection_objective_sha256") for r in training
            ]} if fault_sensitive else {}),
            "backend": backend, "covariance": covariance, "localization": localization,
            "models": [{k: item.get(k) for k in (
                "context", "status", "reason", "provider", "provider_version",
                "features_sha256", "study_sha256", "selected_pipeline",
            )} for item in training],
        })

    @property
    def receipt(self):
        return deepcopy(self._receipt)

    @property
    def calibration_profile(self):
        require(self._calibration is not None, "NO_CALIBRATION")
        return deepcopy(self._calibration.artifact)

    def _bind(self, calibration):
        result = copy(self)
        result._calibration = calibration
        result._receipt = {**self._receipt, "calibration": calibration.summary}
        result._protected = {
            **self._train, "records": self._train["records"] + calibration.artifact["records"]}
        result._protected_signals = self._train_signals.union(
            calibration.artifact["signal_sha256"].values())
        return result

    def calibrate(self, manifest, directory, *, method="knn", alpha=0.1):
        """Return a new calibrated view; the TRAIN-only monitor stays unchanged."""
        require(self._calibration is None, "CALIBRATION_ALREADY_BOUND")
        return self._bind(Calibration.fit(self, manifest, directory, method, alpha))

    def with_calibration(self, profile, *, expected_sha256):
        require(self._calibration is None, "CALIBRATION_ALREADY_BOUND")
        return self._bind(Calibration.restore(self, profile, expected_sha256))

    def _score(self, card, windows, *, independent=False):
        key = _context(card, self._temporal)
        ref = self._references.get(key)
        model = self._predictors.get(None if self._supervised else key)
        # The only supported extrapolation is explicit unseen-environment
        # classification. It never supplies a healthy reference.
        if ref is None and self._trial["validation_target"] != "unseen_environment":
            model = None
        if model is None:
            predictions = [None] * len(windows)
        elif self._network is not None:
            predictions = model.predict([w.values for w in windows], card["environment_id"])
        else:
            predictions = model.predict([w.features for w in windows])
        native = [None] * len(windows)
        if not independent and key in self._native:
            native = self._native[key]([w.values for w in windows])
        alarm = Alarm(self._policy)
        previous = None
        calibrated = (self._calibration.evaluate(key, windows) if self._calibration
                      else [None] * len(windows))
        for window, prediction, extra, decision in zip(
                windows, predictions, native, calibrated, strict=True):
            row = {"start_utc": _stamp(window.start), "decision_utc": _stamp(window.last),
                   "model_prediction": prediction, "torch_like_health": extra}
            if decision is not None:
                row["calibrated"] = decision
            if ref is None:
                yield {**row, "state": "UNKNOWN", "event": None,
                       "reason": "NO_ELIGIBLE_HEALTHY_REFERENCE",
                       "health": None, "localization": None}
                continue
            health = score_health(ref, window.features)
            peak = health["peak_z"]
            directions = {c: ("NORMAL" if abs(z) < self._policy["warning_z"]
                              else "HIGH" if z > 0 else "LOW")
                          for c, z in health["channel_z"].items()}
            if decision is not None and decision["status"] != "READY":
                state, event = "UNKNOWN", None
                row["reason"] = "INSUFFICIENT_CALIBRATION_UNITS"
            elif independent:
                high = decision["alarm"] if decision else peak >= self._policy["alarm_z"]
                state, event = ("DEVIATION" if high else "BELOW_THRESHOLD"), None
            elif decision is not None:
                state, event = alarm.advance(decision["alarm"], decision["watch"], decision["clear"])
            else:
                state, event = alarm.update(peak)
            if not independent:
                health["index_delta"] = (None if previous is None
                                         else health["health_index"] - previous)
                previous = health["health_index"]
            match = None if independent else localize(
                self._policy["signatures"], directions, backend=self._localization)
            yield {**row, "state": state, "event": event, "health": health,
                   "features": window.features, "localization": match}

    def replay(self, run, observations):
        check_run_card(run, self._equipment, self._units)
        windows = read_windows(observations, run, single=False, **self._params)
        _admit_run(self._protected, self._trial, run, windows[0].start)
        require(self._protected_signals.isdisjoint(w.signal_sha256 for w in windows),
                "REPLAY_REUSES_PROTECTED_SIGNAL" if self._calibration else "REPLAY_REUSES_TRAIN_SIGNAL")
        return self._replay_report(run, windows)

    def _replay_report(self, run, windows):
        """Score a session after the selected replay protocol has admitted it."""
        rows = list(self._score(run, windows))
        for row in rows:
            prediction = row["model_prediction"]
            if prediction is None or row["state"] == "UNKNOWN":
                row["evidence_agreement"] = "INSUFFICIENT"
            else:
                model_flag = prediction["predicted_label"] != self._trial["healthy_label"]
                health_flag = (row["calibrated"]["watch"] if self._calibration else
                               row["health"]["peak_z"] >= self._policy["warning_z"])
                row["evidence_agreement"] = ("AGREE" if model_flag == health_flag
                                             else "REVIEW_DISAGREEMENT")
        events = [{"window": i, "decision_utc": row["decision_utc"], "event": row["event"]}
                  for i, row in enumerate(rows, 1) if row["event"]]
        return {
            "schema": "phm.autogen.industrial-replay.v1", "fit": self.receipt,
            "run": deepcopy(run), "window_count": len(rows), "windows": rows,
            "events": events, "last_state": rows[-1]["state"],
            "disagreement_windows": [i for i, r in enumerate(rows, 1)
                                     if r["evidence_agreement"] == "REVIEW_DISAGREEMENT"],
            "scope": "OFFLINE_RESEARCH_ONLY", "independent_validation": False,
        }

    def validate(self, audit, directory):
        """Evaluate a held-out manifest with the frozen in-memory predictor."""
        from .evaluation import evaluate
        return evaluate(self, audit, Path(directory))
