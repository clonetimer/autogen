"""Localize declared fault signatures from discrete, decision-time evidence.

Each signature is a conjunction. Distinct exclusion groups may coexist.
The optional DOR adapter verifies the same decision against its native
ontology and localization contracts without exporting raw observations.
"""
from __future__ import annotations

from collections import Counter
from math import prod

from ..industrial_contracts import ContractRejected
from ..industrial_contracts.contracts import FORBIDDEN_INPUT, IDENT


def _identifier(value):
    return type(value) is str and IDENT.fullmatch(value) is not None


def _channel(value):
    return _identifier(value) and value.lower() not in FORBIDDEN_INPUT


def _check_directions(values):
    if type(values) is not dict or any(
        not _channel(key) or type(state) is not str or state not in ("HIGH", "LOW", "NORMAL")
        for key, state in values.items()
    ):
        raise ContractRejected("INVALID_SENSOR_DIRECTIONS")


def _required_channels(signatures):
    if type(signatures) is not list:
        raise ContractRejected("INVALID_FAULT_SIGNATURES")
    ids, required = set(), set()
    fields = ("fault_id", "component", "exclusion_group")
    for item in signatures:
        if (type(item) is not dict or set(item) != {*fields, "requires"}
                or not all(_identifier(item[key]) for key in fields)):
            raise ContractRejected("INVALID_FAULT_SIGNATURE")
        if item["fault_id"] in ids:
            raise ContractRejected("DUPLICATE_FAULT_ID")
        ids.add(item["fault_id"])
        conditions = item["requires"]
        _check_directions(conditions)
        if not any(state != "NORMAL" for state in conditions.values()):
            raise ContractRejected("ABNORMAL_SIGNATURE_EVIDENCE_REQUIRED")
        required.update(conditions)
    return required


def validate_signatures(signatures, channels):
    """Check the rule set against explicitly available R93 sensor names."""
    if (type(channels) is not list or not all(map(_channel, channels))
            or len(set(channels)) != len(channels)):
        raise ContractRejected("INVALID_LOCALIZATION_CHANNELS")
    if not _required_channels(signatures).issubset(channels):
        raise ContractRejected("UNKNOWN_SIGNATURE_CHANNEL")
    return signatures


def _verify_dor(localize_faults, signatures, directions, status, matches):
    ontology = {
        "contract": "DOR-FAULT-ONTOLOGY/0.5",
        "ontology_id": "phm_design_industrial",
        "provenance": {"sources": ["phm_design.industrial.signatures"]},
        "components": [{"component_id": name}
                       for name in sorted({s["component"] for s in signatures})],
        "sensors": [{"sensor_id": name} for name in directions],
        "faults": [
            {"fault_id": s["fault_id"], "target_component_id": s["component"],
             "exclusion_group": s["exclusion_group"],
             "expected_evidence": [
                 {"scope_type": "SENSOR", "scope_id": name, "expected_state": state}
                 for name, state in s["requires"].items()
             ]} for s in signatures
        ],
    }
    rows = [
        {"scope_type": "SENSOR", "scope_id": name, "evidence_id": name,
         "state": state, "strength": 1.0, "validity": "VALID"}
        for name, state in directions.items()
    ]
    # DOR's default support threshold allows partial matches. Require every
    # declared sensor for this contract, including any NORMAL constraints.
    try:
        result = localize_faults(ontology, rows, min_support=1.0,
                                 max_contradiction_fraction=0.0)
        actual = {h["fault_id"] for h in result["fault_hypotheses"] if h["eligible"]}
        agrees = (result["contract"] == "DOR-LOCALIZATION-RESULT/0.5"
                  and result["status"] == status
                  and actual == {s["fault_id"] for s in matches}
                  and result["safety"]["root_cause_claimed"] is False)
    except (ValueError, KeyError, TypeError) as exc:
        raise ContractRejected("DOR_LOCALIZATION_INVALID") from exc
    if not agrees:
        raise ContractRejected("DOR_LOCALIZATION_DISAGREEMENT")


def localize(signatures, directions, *, backend="builtin"):
    """Return matching fault hypotheses, never a causal diagnosis.

    Missing sensor evidence causes abstention even if another rule matches,
    because the missing channel could conceal an alternative explanation.
    """
    if type(backend) is not str or backend not in ("builtin", "dor"):
        raise ContractRejected("UNKNOWN_LOCALIZATION_BACKEND")
    required = _required_channels(signatures)
    _check_directions(directions)
    if backend == "dor":
        try:
            from dor import localize_faults
        except ImportError as exc:
            raise ContractRejected("DOR_UNAVAILABLE: install dor-diagnostic-stack") from exc

    matches = []
    if not signatures:
        status = "UNSUPPORTED"
    elif not required.issubset(directions):
        status = "ABSTAIN"
    else:
        matches = [s for s in signatures if s["requires"].items() <= directions.items()]
        groups = Counter(s["exclusion_group"] for s in matches)
        if not matches:
            status = "UNKNOWN"
        elif prod(groups.values()) > 32:  # DOR v0.5 candidate-set cap
            status = "ABSTAIN"
        elif len(groups) < len(matches):
            status = "ALTERNATIVES"
        else:
            status = "SUPPORTED"
        if backend == "dor":
            _verify_dor(localize_faults, signatures, directions, status, matches)
    return {
        "status": status, "backend": backend, "root_cause_claimed": False,
        "candidates": [
            {"fault_id": s["fault_id"], "component": s["component"],
             "exclusion_group": s["exclusion_group"], "evidence": dict(s["requires"])}
            for s in matches if status != "ABSTAIN"
        ],
    }
