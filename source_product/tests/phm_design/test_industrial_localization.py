"""Synthetic sensor evidence for the industrial localization contract."""
import json
import sys
from types import SimpleNamespace

import pytest

from phm_design.industrial.localization import localize, validate_signatures
from phm_design.industrial_contracts import ContractRejected


RULE = {
    "fault_id": "COOLING_LOSS", "component": "cooler", "exclusion_group": "thermal",
    "requires": {"temperature": "HIGH", "pressure": "LOW"},
}
EVIDENCE = dict(RULE["requires"])
OTHER = dict(RULE, fault_id="BLOCKAGE", component="pipe")
INDEPENDENT = dict(OTHER, exclusion_group="flow")


@pytest.mark.parametrize("rules,states,expected,count", [
    ([], EVIDENCE, "UNSUPPORTED", 0),
    ([RULE], {}, "ABSTAIN", 0),
    ([RULE], {"temperature": "HIGH"}, "ABSTAIN", 0),
    ([RULE], dict(EVIDENCE, pressure="NORMAL"), "UNKNOWN", 0),
    ([RULE], dict(EVIDENCE, pressure="HIGH"), "UNKNOWN", 0),
    ([RULE], EVIDENCE, "SUPPORTED", 1),
    ([RULE, OTHER], EVIDENCE, "ALTERNATIVES", 2),
    ([RULE, INDEPENDENT], EVIDENCE, "SUPPORTED", 2),
    ([dict(RULE, fault_id=f"F{i}") for i in range(33)], EVIDENCE, "ABSTAIN", 0),
    ([dict(RULE, requires=dict(EVIDENCE, flow="NORMAL"))],
     dict(EVIDENCE, flow="NORMAL"), "SUPPORTED", 1),
])
@pytest.mark.parametrize("backend", ["builtin", "dor"])
def test_evidence_decisions(rules, states, expected, count, backend):
    if backend == "dor":
        pytest.importorskip("dor")
    result = localize(rules, states, backend=backend)
    assert result["backend"] == backend
    assert result["status"] == expected
    assert result["root_cause_claimed"] is False
    assert len(result["candidates"]) == count
    for candidate, rule in zip(result["candidates"], rules):
        assert candidate["fault_id"] == rule["fault_id"]
        assert candidate["component"] == rule["component"]
        assert candidate["evidence"] == rule["requires"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_normal_constraints_do_not_become_faults():
    rules = [RULE, dict(OTHER, requires=dict(EVIDENCE, pressure="NORMAL"))]
    assert validate_signatures(rules, list(EVIDENCE)) == rules
    result = localize(rules, EVIDENCE)
    assert [item["fault_id"] for item in result["candidates"]] == ["COOLING_LOSS"]
    result["candidates"][0]["evidence"].clear()
    assert RULE["requires"] == EVIDENCE


@pytest.mark.parametrize("bad", [
    None, {}, [None], [RULE, RULE], [dict(RULE, extra=True)],
    [dict(RULE, component="")], [dict(RULE, fault_id=1)],
    [dict(RULE, requires={})], [dict(RULE, requires={"pressure": "NORMAL"})],
    [dict(RULE, requires={"label": "HIGH"})],
    [dict(RULE, requires={"temperature": "UNKNOWN"})],
])
def test_bad_signatures_rejected(bad):
    with pytest.raises(ContractRejected):
        validate_signatures(bad, list(EVIDENCE))
    with pytest.raises(ContractRejected):
        localize(bad, EVIDENCE)


@pytest.mark.parametrize("channels", [["pressure"], ["temperature", "temperature"],
                                       ["label"], [1], None])
def test_channel_allowlist(channels):
    with pytest.raises(ContractRejected):
        validate_signatures([RULE], channels)


def test_bad_observation_or_backend():
    with pytest.raises(ContractRejected):
        localize([RULE], dict(EVIDENCE, fault_label="HIGH"))
    with pytest.raises(ContractRejected):
        localize([RULE], dict(EVIDENCE, pressure=float("nan")))
    with pytest.raises(ContractRejected):
        localize([RULE], EVIDENCE, backend="other")


def test_no_silent_dor_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "dor", None)
    assert localize([RULE], EVIDENCE)["status"] == "SUPPORTED"
    with pytest.raises(ContractRejected, match="DOR_UNAVAILABLE"):
        localize([RULE], EVIDENCE, backend="dor")


def test_native_result_must_agree(monkeypatch):
    def disagree(*args, **kwargs):
        return {"contract": "DOR-LOCALIZATION-RESULT/0.5", "fault_hypotheses": [],
                "status": "UNKNOWN"}

    monkeypatch.setitem(sys.modules, "dor", SimpleNamespace(localize_faults=disagree))
    with pytest.raises(ContractRejected, match="DOR_LOCALIZATION_DISAGREEMENT"):
        localize([RULE], EVIDENCE, backend="dor")
