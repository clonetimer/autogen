"""Offline fleet redesign, independent paired acceptance and reversible versions."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from ..industrial_contracts import compile_source_plan
from ..industrial_contracts.contracts import _fingerprint, validate_calibration_dataset
from ..industrial_contracts.json_io import read_json
from . import _store as store
from .adaptation_intake import check_snapshot, enrollment, protect_auxiliary
from .autodesign import _design_project
from .waveform import fit_options
from .calibration import fit_cutoff
from .evaluation import _score_held, _validated_windows
from .future import replay_future
from .gates import evaluate_gate, validate_policy
from .intake import compose_project
from .localization import localize
from .telemetry import check_run_card, load_records, read_windows, require, utc, validate_monitor


def _assets(rows):
    return {r["physical_id"] for r in rows}


def _cards(root):
    cards = {name: read_json(root / (name + ".json"))
             for name in ("equipment", "trial", "train", "monitor", "calibration")}
    equipment, trial, train = cards["equipment"], cards["trial"], cards["train"]
    compile_source_plan(equipment, train, trial)
    validate_monitor(equipment, trial, cards["monitor"])
    validate_calibration_dataset(cards["calibration"], equipment, trial)
    cal = cards["calibration"]
    source = [r for r in cal["records"] if r["role"] == "TRAIN"]
    require(_fingerprint({**cal, "records": source}) == _fingerprint(train),
            "CALIBRATION_TRAIN_MISMATCH")
    return cards


def _check_separation(rows, signals, past, previous_signals, split, *, forward=True):
    """Reject role reuse across revisions, including rejected and rolled-back trials."""
    require(_assets(rows).isdisjoint(_assets(past)) or split["mode"] == "temporal_forward",
            "HISTORICAL_DEVICE_REUSED")
    for key in ("record_id", "source_sha256"):
        require({r[key] for r in rows}.isdisjoint(r[key] for r in past),
                "HISTORICAL_RECORD_REUSED")
    sessions = {(r["physical_id"], r["session_id"]) for r in past}
    require(sessions.isdisjoint((r["physical_id"], r["session_id"]) for r in rows),
            "HISTORICAL_SESSION_REUSED")
    require(signals.isdisjoint(previous_signals), "HISTORICAL_SIGNAL_REUSED")
    if forward and split["mode"] == "temporal_forward":
        last = {}
        for row in past:
            asset = row["physical_id"]
            end = utc(row["end_utc"])
            last[asset] = max(last.get(asset, end), end)
        for row in rows:
            end = last.get(row["physical_id"])
            if end is not None:
                require((utc(row["start_utc"]) - end).total_seconds() >= split["embargo_seconds"],
                        "HISTORICAL_EMBARGO_OR_REWIND")


def _same_source(rows, hashes, prior, split):
    """A record can return on a new branch, but not with a different role or label."""
    historical = prior["cards"]["calibration"]["records"]
    index = {r["record_id"]: r for r in historical}
    digests = set(prior["source_signals"].values())
    def identity(row):
        if split["mode"] == "temporal_forward":
            return row["physical_id"], row["session_id"]
        return row["physical_id"]
    owners = {identity(r): r["role"] for r in historical}
    for row in rows:
        rid = row["record_id"]
        require(owners.get(identity(row), row["role"]) == row["role"],
                "HISTORICAL_ROLE_CHANGED")
        if rid in index or hashes[rid] in digests:
            require(index.get(rid) == row and prior["source_signals"].get(rid) == hashes[rid],
                    "HISTORICAL_SOURCE_CHANGED")


def _source_digests(root, cards, *, neural):
    """Bind normalized time and raw numerical content independently."""
    hz, _ = validate_monitor(cards["equipment"], cards["trial"], cards["monitor"])
    hashes, waves = {}, set()
    for role in ("TRAIN", "CALIBRATION"):
        records = [r for r in cards["calibration"]["records"] if r["role"] == role]
        windows = load_records(root / role.lower(), records,
                               time_field=cards["equipment"]["time_field"],
                               channels=cards["trial"]["input_channels"],
                               policy=cards["monitor"], hz=hz)
        hashes.update({rid: w.signal_sha256 for rid, w in windows.items()})
        if neural:
            raw = {_fingerprint(w.values) for w in windows.values()}
            require(waves.isdisjoint(raw), "NEURAL_CALIBRATION_WAVEFORM_REUSED")
            waves.update(raw)
    return hashes, waves


def _check_binding(prior, binding):
    # Legacy fleets and fleets with a design contract cannot be interleaved.
    # In particular, do not discard target meaning in a legacy update call.
    old = prior["report"].get("input_contract")
    require((old is None and binding is None) or
            (old is not None and binding is not None
             and old["interface_sha256"] == binding["interface_sha256"]),
            "REGISTRY_INPUT_CONTRACT_CHANGED")


def _guard_source(db, root, cards, options, policy, binding=None):
    """Disallow using yesterday's audit as today's fitting or calibration sample."""
    train = cards["train"]
    source = cards["calibration"]["records"]
    split = train["split_protocol"]
    hashes, waves = (_source_digests(root, cards, neural=True)
                     if "neural" in options else (None, set()))
    for _, prior in store.versions(db):
        _check_binding(prior, binding)
        require(prior["policy"] == policy and prior["options"] == options,
                "REGISTRY_POLICY_CHANGED")
        for name in ("equipment", "trial", "monitor"):
            require(_fingerprint(cards[name]) == _fingerprint(prior["cards"][name]),
                    "REGISTRY_PROJECT_CHANGED")
        require({**train, "records": []} == {**prior["cards"]["train"], "records": []},
                "REGISTRY_DATASET_CHANGED")
        if hashes is None:
            hashes, waves = _source_digests(root, cards, neural=False)
        _same_source(source, hashes, prior, split)
        protect_auxiliary(prior.get("auxiliary"), source, hashes.values(), waves)
        # Previously admitted source records may legitimately predate a temporal audit.
        prior_held = prior["held"]
        if split["mode"] == "temporal_forward":
            # Only the same asset's future evaluation can follow its training.
            # Source rows must stay strictly earlier than the first historical audit.
            first = {}
            for r in prior_held:
                t = utc(r["start_utc"])
                first[r["physical_id"]] = min(t, first.get(r["physical_id"], t))
            for row in source:
                t = first.get(row["physical_id"])
                if t is not None:
                    require((t - utc(row["end_utc"])).total_seconds() >= split["embargo_seconds"],
                            "HISTORICAL_TRAIN_AFTER_AUDIT")
        _check_separation(source, set(hashes.values()), prior_held, prior["held_signals"],
                          split, forward=False)
        require(waves.isdisjoint(prior.get("held_waves", ())), "HISTORICAL_AUDIT_WAVEFORM")
    return hashes, waves


def _fit(root, cards, options, **state):
    """Recompute both design and cutoffs from source. Holdout labels are absent."""
    parameters = {k: v for k, v in options.items() if k != "alpha"}
    model, design = _design_project(root, **parameters, **state)
    require(design["input_trial_sha256"] == _fingerprint(cards["trial"])
            and _fingerprint(model._equipment) == _fingerprint(cards["equipment"])
            and _fingerprint(model._policy) == _fingerprint(cards["monitor"])
            and _fingerprint(model._train) == _fingerprint(cards["train"]),
            "PROJECT_CHANGED_DURING_FIT")
    if options["localization"] == "dor":
        # Validation is window-level only. Check that the requested replay provider
        # is installed and accepts this ontology before allowing a version switch.
        localize(model._policy["signatures"], {c: "NORMAL" for c in model._channels},
                 backend="dor")
    calibrated = model.calibrate(cards["calibration"], root / "calibration",
                                 method=design["health_design"]["method"], alpha=options["alpha"])
    return calibrated, design


def _restore(db, doc, root):
    store.materialize(db, doc, root)
    restored = None
    if "neural" in doc["options"]:
        routes = doc.get("routes")
        network = routes["overrides"].get(routes["target"]) if routes else doc.get("network")
        require(network and "neural" in doc["report"], "NEURAL_SNAPSHOT_MISSING")
        check_snapshot(doc)
        restored = (network, doc["report"]["neural"]["study"])
    monitor, design = _fit(root, doc["cards"], doc["options"], restored=restored,
                           routes=doc.get("routes"))
    require(design["selection_sha256"] == doc["report"]["selection_sha256"]
            and monitor._receipt["calibration"] == doc["report"]["calibration"],
            "VERSION_NOT_REPRODUCIBLE")
    return monitor


def _assert_coverage(gate, train, held):
    """Do not quietly omit old contexts from a new validation population."""
    temporal = train["split_protocol"]["mode"] == "temporal_forward"
    def key(row):
        return (row["physical_id"] + "/" if temporal else "") + row["environment_id"]
    counts = defaultdict(set)
    for row in held:
        counts[key(row)].add(row["physical_id"])
    for name in sorted({key(row) for row in train["records"]}):
        if name not in counts:
            gate["reasons"].append(name + "/MISSING_VALIDATION_CONTEXT")
        elif not temporal and len(counts[name]) < gate["policy"]["min_devices"]:
            gate["reasons"].append(name + "/INSUFFICIENT_VALIDATION_DEVICES")
    gate["passed"] = not gate["reasons"]


def _assessment(db, root, cards, model, incumbent, policy, auxiliary, source_waves):
    # Candidate has the entire parent TRAIN and CAL prefixes. Its role checks are
    # stricter than the parent's. Both predictors receive exactly the same windows.
    result, held, windows = _validated_windows(model, read_json(root / "audit.json"),
                                               root / "validation")
    signals = {w.signal_sha256 for w in windows.values()}
    waves = {_fingerprint(w.values) for w in windows.values()} if model._network else set()
    protect_auxiliary(auxiliary, held, signals, waves)
    require(waves.isdisjoint(source_waves), "NEURAL_VALIDATION_WAVEFORM_REUSED")
    legacy_count = 0
    for _, prior in store.versions(db):
        protect_auxiliary(prior.get("auxiliary"), held, signals, waves)
        _check_separation(held, signals, prior["held"] + prior["cards"]["calibration"]["records"],
                          prior["held_signals"] + list(prior["source_signals"].values()),
                          cards["train"]["split_protocol"])
        require(waves.isdisjoint(prior.get("protected_waves", ())), "HISTORICAL_WAVEFORM_REUSED")
        legacy_count += int("protected_waves" not in prior)

    def measure(fitted):
        scored = _score_held(fitted, result, held, windows)
        scored.pop("fit")
        scored["held_sha256"] = _fingerprint(held)
        scored["design_sha256"] = fitted._receipt["design_sha256"]
        scored["calibration_sha256"] = fitted._receipt["calibration"]["calibration_sha256"]
        return scored
    new = measure(model)
    old = measure(incumbent) if incumbent else None
    gate = evaluate_gate(old, new, policy)
    assessment = dict(gate=gate, incumbent=old, candidate=new)
    if incumbent is not None and model._network is not None:
        from .neural_audit import audit_controls

        # No strategy changes after opening independent observations. Compare
        # raw predictions even where the parent has no calibrated reference.
        study = model._neural["study"]
        added = set(study["new_devices"])
        targets = {r["environment_id"] for r in cards["train"]["records"]
                   if r["physical_id"] in added}
        audit = audit_controls(model._controls, study["selected_strategy"], cards["trial"],
                               held, windows, targets, policy, routes=model._routes,
                               adaptation=auxiliary is not None)
        if auxiliary:
            audit["legacy_versions_without_wave_hashes"] = legacy_count
        assessment["transfer_audit"] = audit
        gate["reasons"].extend(audit["reasons"])
    _assert_coverage(gate, cards["train"], held)
    return assessment, held, sorted(signals), waves


def _report(doc, version, active, revision):
    if not doc["report"]["gate"]["passed"]:
        state = "REJECTED"
    elif version == active:
        state = "ACTIVE"
    elif revision == doc["basis_revision"] and doc["parent"] == active:
        state = "PENDING"
    else:
        state = "INACTIVE"
    return {**doc["report"], "version": version, "parent": doc["parent"],
            "active": active, "revision": revision, "decision": state}


def _propose(db, root, policy, options, activate, incumbent=None, intake=None, unlabeled=None,
             binding=None):
    require(type(activate) is bool, "ACTIVATION_FLAG")
    revision, parent = store.head(db)
    cards = _cards(root)
    require(unlabeled is None or "neural" in options, "UNLABELED_REQUIRES_NEURAL_VERSION")
    hashes, waves = _guard_source(db, root, cards, options, policy, binding)
    state, auxiliary = {}, None
    if incumbent is not None and "neural" in options:
        require(incumbent._network is not None, "NEURAL_PARENT_REQUIRED")
        if unlabeled is not None or incumbent._routes:
            state, auxiliary = enrollment(db, unlabeled, incumbent, cards, intake["new_devices"],
                                          hashes, waves)
        else:
            state = dict(parent=incumbent._network, new_devices=intake["new_devices"])
    model, design = _fit(root, cards, options, **state)
    result, held, signals, held_waves = _assessment(
        db, root, cards, model, incumbent, policy, auxiliary, waves)
    train = cards["train"]["records"]
    devices = sorted(_assets(train))
    report = {
        **design, **result,
        "schema": "phm.autogen.industrial-update.v1",
        "scope": "OFFLINE_PAIRED_VALIDATION", "independent_validation": True,
        "continuous_alarm_evaluated": False, "generalization_proven": False,
        "policy": policy, "options": options, "calibration": model._receipt["calibration"],
        "new_devices": intake["new_devices"] if intake else devices, "intake": intake,
        "training": {"records": len(train), "devices": len(devices),
                     "calibration_records": len(cards["calibration"]["records"]) - len(train)},
    }
    if binding is not None:
        report["input_contract"] = binding
    doc = {"parent": parent, "basis_revision": revision, "cards": cards,
           "held": held, "held_signals": signals,
           "source_signals": {**model._train_digests, **model._calibration.artifact["signal_sha256"]},
           "policy": policy, "options": options, "report": report}
    if model._network is not None:
        if model._routes:
            doc["routes"] = model._routes
        else:
            doc["network"] = model._network
        require(hashes == doc["source_signals"], "NEURAL_SOURCE_CHANGED_DURING_FIT")
        doc["protected_waves"] = sorted(waves | held_waves)
        doc["held_waves"] = sorted(held_waves)
        if auxiliary:
            doc["auxiliary"] = auxiliary
    version = store.save(db, root, doc)
    if activate and result["gate"]["passed"]:
        store.switch(db, "ACTIVATE", version)
        revision, parent = store.head(db)
    return _report(doc, version, parent, revision)


class ModelRegistry:
    """One local SQLite file per equipment contract. Versions are verified fit recipes."""

    def __init__(self, path):
        self.path = Path(path)

    def register(self, project, *, policy, alpha=0.1, backend=None, neural=None,
                 localization="builtin", covariance=False, activate_if_passed=False,
                 _binding=None):
        """Design and evaluate a first version. Activation is always opt-in."""
        policy = validate_policy(policy)
        fit_cutoff([], alpha)
        options = dict(**fit_options(backend, neural), localization=localization,
                       covariance=covariance, alpha=alpha)
        with store.transaction(self.path, write=True, create=True) as db:
            require(store.head(db)[1] is None, "REGISTRY_ALREADY_ACTIVE")
            return _propose(db, Path(project), policy, options, activate_if_passed,
                            binding=_binding)

    def update(self, incoming, *, activate_if_passed=False, expected_active=None, unlabeled=None,
               _binding=None):
        """Append only new assets. Inherit the active design and acceptance policy."""
        with store.transaction(self.path, write=True) as db, TemporaryDirectory() as tmp:
            _, active = store.head(db)
            require(active is not None, "NO_ACTIVE_MODEL")
            require(expected_active is None or active == expected_active, "ACTIVE_CHANGED")
            parent = store.snapshot(db, active)
            _check_binding(parent, _binding)
            source, target = Path(tmp) / "parent", Path(tmp) / "candidate"
            old = _restore(db, parent, source)
            intake = compose_project(source, incoming, target)
            return _propose(db, target, parent["policy"], parent["options"],
                            activate_if_passed, incumbent=old, intake=intake, unlabeled=unlabeled,
                            binding=_binding)

    def activate(self, version):
        """Compare-and-swap: a stale review cannot overwrite a later model."""
        with store.transaction(self.path, write=True) as db, TemporaryDirectory() as tmp:
            doc = store.snapshot(db, version)
            require(doc["report"]["gate"]["passed"], "GATE_REJECTED")
            require(store.head(db) == (doc["basis_revision"], doc["parent"]), "STALE_REVIEW")
            _restore(db, doc, Path(tmp) / "candidate")
            return store.switch(db, "ACTIVATE", version)

    def rollback(self, *, expected_active):
        with store.transaction(self.path, write=True) as db, TemporaryDirectory() as tmp:
            _, active = store.head(db)
            require(active and active == expected_active, "ACTIVE_CHANGED")
            parent = store.snapshot(db, active)["parent"]
            require(parent is not None, "NO_PREVIOUS_VERSION")
            doc = store.snapshot(db, parent)
            require(doc["report"]["gate"]["passed"], "GATE_REJECTED")
            _restore(db, doc, Path(tmp) / "previous")
            return store.switch(db, "ROLLBACK", parent)

    def status(self):
        with store.transaction(self.path) as db:
            revision, active = store.head(db)
            versions = []
            for version, doc in store.versions(db):
                report = _report(doc, version, active, revision)
                versions.append({k: report[k] for k in (
                    "version", "parent", "decision", "training", "new_devices")})
            transitions = [dict(revision=r, action=a, previous=p, active=v) for r, a, p, v in
                           db.execute("SELECT revision,action,previous,active FROM transitions "
                                      "ORDER BY revision")]
            return {"schema": "phm.autogen.registry.v1", "revision": revision,
                    "active": active, "versions": versions, "transitions": transitions}

    def review(self, version):
        with store.transaction(self.path) as db:
            revision, active = store.head(db)
            return _report(store.snapshot(db, version), version, active, revision)

    def _input_basis(self, expected, rows, values):
        """One read snapshot for planning. Do not return historical scores or labels."""
        with store.transaction(self.path) as db:
            require(store.head(db)[1] == expected, "ACTIVE_CHANGED")
            parent = store.snapshot(db, expected)
            source = parent["cards"]["calibration"]["records"]
            require(_assets(rows).isdisjoint(_assets(source)), "INTAKE_NEW_DEVICE_REQUIRED")
            # Ignore the clock here. A shifted, renamed source waveform
            # cannot be admitted as an independent new training device.
            moving = {_fingerprint(w) for w in values.values() if any(t != w[0] for t in w)}
            require(moving.isdisjoint(parent.get("protected_waves", ())),
                    "HISTORICAL_TRAIN_WAVEFORM_REUSED")
            ids = {r["record_id"] for r in rows}
            require(ids.isdisjoint(r["record_id"] for r in source), "INTAKE_RECORD_REUSED")
            for _, prior in store.versions(db):
                require(moving.isdisjoint(prior.get("held_waves", ())),
                        "HISTORICAL_TRAIN_WAVEFORM_REUSED")
                require(_assets(rows).isdisjoint(_assets(prior["held"])),
                        "HISTORICAL_DEVICE_REUSED")
                require(ids.isdisjoint(r["record_id"] for r in prior["held"]),
                        "HISTORICAL_RECORD_REUSED")
            report = parent["report"]
            return dict(input_contract=report.get("input_contract", {}),
                        selected_spec=report.get("neural", {}).get("study", {}).get("selected_spec"),
                        routed="routes" in parent, records=report["training"]["records"])

    def _load_active(self, expected_active):
        """Return one consistent read snapshot; prediction does not retain database locks."""
        with store.transaction(self.path) as db, TemporaryDirectory() as tmp:
            revision, active = store.head(db)
            require(active is not None, "NO_ACTIVE_MODEL")
            require(expected_active is None or expected_active == active, "ACTIVE_CHANGED")
            model = _restore(db, store.snapshot(db, active), Path(tmp) / "active")
            history, signals = {}, set()
            model._auxiliary_waves = set()
            for _, doc in store.versions(db):
                for r in doc["held"] + doc["cards"]["calibration"]["records"]:
                    history[_fingerprint(r)] = r
                if batch := doc.get("auxiliary"):
                    for row in batch["records"]:
                        history[_fingerprint(row)] = row
                    signals.update(batch["receipt"]["signal_sha256"].values())
                    model._auxiliary_waves.update(batch["receipt"]["wave_sha256"].values())
                signals.update(doc["held_signals"])
                signals.update(doc["source_signals"].values())
            return model, history.values(), signals, active, revision

    def screen(self, run, observations, *, expected_active=None):
        """Check a previously unseen asset before admission. Never learn its labels."""
        model, history, signals, active, revision = self._load_active(expected_active)
        check_run_card(run, model._equipment, model._units)
        require(run["physical_id"] not in _assets(history), "SCREEN_DEVICE_ALREADY_SEEN")
        require(all(r["source_sha256"] != run["source_sha256"] for r in history),
                "SCREEN_BYTES_REUSED")
        windows = read_windows(observations, run, single=False, **model._params)
        require(signals.isdisjoint(w.signal_sha256 for w in windows), "SCREEN_SIGNAL_REUSED")
        if model._auxiliary_waves:
            require(model._auxiliary_waves.isdisjoint(_fingerprint(w.values) for w in windows),
                    "UNLABELED_WAVEFORM_REUSED")
        # For future_same_device the unseen asset has no eligible reference or
        # fitted context. Explicitly abstain, even if it has a familiar mode.
        report = model._replay_report(run, windows)
        covered = sum(row["state"] != "UNKNOWN" and row["model_prediction"] is not None
                      for row in report["windows"])
        return {**report, "scope": "NEW_DEVICE_SCREEN_ONLY",
                "active_version": active, "registry_revision": revision,
                "assessment_coverage": covered / len(windows),
                "reference_status": "AVAILABLE" if covered == len(windows) else "NEEDS_DATA",
                "learned_from_run": False}

    def replay(self, run, observations, *, embargo_seconds, expected_active=None):
        """Score a known device's later session without creating validation evidence."""
        model, history, signals, active, revision = self._load_active(expected_active)
        report = replay_future(model, run, observations, embargo_seconds=embargo_seconds,
                               excluded_records=history, excluded_signals=signals)
        return {**report, "active_version": active, "registry_revision": revision}
