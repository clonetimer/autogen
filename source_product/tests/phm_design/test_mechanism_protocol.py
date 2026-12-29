"""Equipment semantics, catalogue-independent compilation and visibility."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from phm_design.composition.documents import load_file
from phm_design.mechanism import build, policy, validate, schema
from phm_design.mechanism.equations import predict
from phm_design.mechanism.statistics import discover

EX = Path(__file__).resolve().parents[2] / "examples/mechanism"


@pytest.fixture
def card():
    return load_file(EX / "card.json")


def _link(card, kind, left, right, source="spec", **options):
    card["relations"].append(dict(id=f"x{len(card['relations'])}", kind=kind, inputs=[left],
                                  outputs=[right], evidence=[source], note="test", condition="test", **options))


def _target(card, k):
    return next(t for t in policy(build(card))["targets"] if t["channel"] == k)


def test_schema_and_semantics(card):
    pristine = deepcopy(card)
    spec = schema()
    assert spec["additionalProperties"] is False
    assert spec["properties"]["schema"]["const"] == card["schema"]
    assert spec["$schema"].endswith("2020-12/schema")
    g = build(card)
    assert g["counts"]["by_scope"] == {"REFERENCE": 8, "PROPOSED": 1}
    assert g["edges"][6]["inputs"] == ["T_in", "T_out"]
    assert not g["edges"][7]["directed"]
    assert g["edges"][8]["status"] == "proposed"
    g["nodes"][0]["label"] = "modified"
    assert card == pristine
    with pytest.raises(ValueError, match="ARTIFACT_CHANGED"):
        policy(g)


@pytest.mark.parametrize("part,pos,patch", [
    ("channels", 0, dict(id="plant")), ("channels", 0, dict(id="t_OUT")),
    ("channels", 0, dict(unit="\n")), ("channels", 0, dict(hz=float("nan"))),
    ("channels", 2, dict(role="sensor")), ("channels", 1, dict(hz=2)),
    ("channels", 1, dict(role="unknown")), ("channels", 0, dict(unit="V")),
    ("channels", 4, dict(role="sensor")), ("channels", 3, dict(unit="K")),
    ("evidence", 0, dict(scope="TRAIN_ONLY")), ("evidence", 0, dict(scope="PROPOSED")),
    ("relations", 0, dict(evidence=["missing"])), ("relations", 0, dict(outputs=["unknown"])),
    ("relations", 0, dict(kind="measures")), ("relations", 0, dict(inputs=["exchanger"])),
    ("relations", 6, dict(formula={"op": "__import__('os')"})),
    ("relations", 6, dict(lag_steps=1)), ("relations", 6, dict(id="inferred.train")),
    ("relations", 6, dict(script="x")), ("relations", 7, dict(kind="mask")),
    ("relations", 7, dict(formula={"op": "sum"})), ("relations", 7, dict(lag_steps=0)),
    ("relations", 7, dict(outputs=["T_out", "backup"])),
    ("relations", 7, dict(inputs=["backup"])), ("relations", 8, dict(outputs=["plant"])),
])
def test_closed_protocol(card, part, pos, patch):
    card[part][pos].update(patch)
    with pytest.raises(ValueError):
        validate(card)


def test_no_metadata_as_channel(card):
    card["exclude_fields"].append("t_IN")
    with pytest.raises(ValueError, match="USE_CHANNEL_POLICY"):
        build(card)


def test_causal_claim_not_supported_by_observation(card):
    card["evidence"][1].update(kind="observation", scope="RETROSPECTIVE")
    with pytest.raises(ValueError, match="OBSERVATION_AS_MECHANISM"):
        build(card)


def test_structural_cycle_but_physical_feedback_allowed(card):
    _link(card, "transfer", "T_in", "T_out", "guess")
    _link(card, "transfer", "T_out", "T_in", "guess")
    validate(card)
    _link(card, "contains", "exchanger", "plant")
    with pytest.raises(ValueError, match="CONTAINMENT_CYCLE"):
        validate(card)


def test_derived_cycle_must_be_delayed(card):
    card["channels"][0]["role"] = "derived"
    _link(card, "derives", "delta", "T_in")
    with pytest.raises(ValueError, match="DERIVATION_CYCLE"):
        validate(card)
    card["relations"][-1]["lag_steps"] = 1
    validate(card)


def test_shared_point(card):
    _link(card, "measures", "plant", "backup")
    g = build(card)
    assert [(r["code"], r["subject"]) for r in g["review"] if r["code"] == "SHARED_POINT"] == [
        ("SHARED_POINT", "backup")]
    assert sum(n["id"] == "backup" for n in g["nodes"]) == 1


def test_transitive_restrictions(card):
    assert _target(card, "backup")["blocked"] == ["T_in", "backup", "delta"]
    assert _target(card, "delta")["state"] == "review"
    card["channels"][3]["use"] = "exclude"
    rules = policy(build(card))
    assert rules["indirect_holds"] == ["T_in", "delta"]
    assert _target(card, "run")["allowed"] == ["T_out"]
    assert _target(card, "backup")["state"] == "excluded"


def test_review_ambiguous_derivation(card):
    card["relations"].pop(6)
    assert "delta" in policy(build(card))["review_only"]
    assert "delta" not in _target(card, "run")["allowed"]


def test_retrospective_and_hypothetical_alias_ignored_until_independent_rule(card):
    card["evidence"].append(dict(id="audit", kind="observation", scope="RETROSPECTIVE",
                                 source="retrospective", note="test"))
    for src in ("audit", "guess"):
        card["relations"][7]["evidence"] = [src]
        assert "T_in" in _target(card, "backup")["allowed"]
    card["evidence"].append(dict(id="prior", kind="policy", scope="PROPOSED",
                                 source="rule", note="test"))
    _link(card, "mask", "T_in", "backup", "prior")
    assert "T_in" in _target(card, "backup")["blocked"]
    card["channels"][3]["use"] = "exclude"
    assert "T_in" in _target(card, "run")["allowed"]


def test_training_rebuild_alone_does_not_create_transfer(card):
    card["relations"] = []
    ids = ["T_in", "T_out", "backup"]
    v = np.arange(128, dtype=float)
    obs = discover(ids, ["℃"]*3, np.c_[v, 2*v, v], np.zeros(128, int), train_end=128)
    g = build(card, obs)
    assert g["counts"]["by_kind"] == {"alias": 1, "association": 2}
    assert not any(t["directed"] for t in g["edges"])
    assert policy(g)["mask_groups"] == [["T_in", "backup"]]
    card["channels"][0]["unit"] = "K"
    with pytest.raises(ValueError, match="OBSERVATION_BINDING"):
        build(card, obs)
    card["channels"][0].update(unit="℃", hz=2)
    with pytest.raises(ValueError, match="OBSERVATION_CLOCK"):
        build(card, obs)


@pytest.mark.parametrize("op,units,result", [
    ("temperature_span", ["°F", "°F", "K"], 10.), ("temperature_span", ["℃", "℃", "K"], 18.),
    ("dc_power", ["V", "A", "W"], 40.), ("sum", ["W"]*3, 22.), ("difference", ["Pa"]*3, 18.)])
def test_formula_order(op, units, result):
    assert predict({"op": op}, units[:-1], units[-1], [[20, 2]])[0] == pytest.approx(result)


@pytest.mark.parametrize("op,units,x", [
    ("sum", ["℃"]*3, [[3, 1]]), ("sum", ["W"]*3, [[np.inf, 1]]),
    ("difference", ["℃", "K", "℃"], [[3, 1]]), ("dc_power", ["A", "V", "W"], [[3, 1]]),
    ("dc_power", ["V", "A", "W"], [[1e200, 1e200]]), ("temperature_span", ["°F", "°C", "K"], [[2, 1]])])
def test_formula_reject(op, units, x):
    with pytest.raises(ValueError):
        predict({"op": op}, units[:-1], units[-1], x)
