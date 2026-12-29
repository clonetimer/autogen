"""Synthetic catalog and explicit topology projections only."""
from copy import deepcopy

import pytest

from phm_design.io import digest
from phm_design.mechanism.catalog import from_catalog


def field(key, role="sensor", unit="bar", **extra):
    return dict(id=key, label_zh="观测 " + key, role=role, unit=unit, nominal_export_hz=2, **extra)


def catalog(*channels, **changes):
    entry = dict(id="synthetic", title="合成目录", origin="合成", scale="两个阶段",
                 link="https://example.org/data", data="https://example.org/source",
                 verified="仅合成示例", mechanism="输入之间的关系待验证", labels="无故障标签",
                 split="按采集批次隔离", task="成组重建", exclude=["sample_id"],
                 mask_together=[], relations=[], channels=list(channels))
    return {**entry, **changes}


def declaration(tag, basis, inputs, outputs):
    return dict(relation=tag, basis=basis, inputs=inputs, outputs=outputs)


def test_untyped_fields_exclusions_and_order():
    d = catalog(field("a", "模拟量"), field("b", "新设备字段"), field("c", "虚拟量"),
                field("d", unit_check="原单位标注待核实"), field("e", "效率指标"),
                field("f", "工况"), exclude=["label", "f"])
    c = from_catalog(d)
    assert c["exclude_fields"] == ["label"]
    assert c["entities"][0]["kind"] == "scope"
    assert all(r["kind"] == "measures" for r in c["relations"])
    assert [x["use"] for x in c["channels"]] == ["input", "review", "exclude", "review", "exclude", "exclude"]
    assert [x["role"] for x in c["channels"]] == ["sensor", "unknown", "derived", "sensor", "derived", "context"]


def test_retrospective_alias_and_independent_policy():
    d = catalog(field("a"), field("b"),
                relations=[declaration("near_duplicate", "documented_and_observed", ["a"], ["b"])],
                mask_together=[["b", "a"]])
    original = deepcopy(d)
    c = from_catalog(d)
    assert c == from_catalog(d)
    assert d == original
    evidence = {e["id"]: e for e in c["evidence"]}
    alias, mask = c["relations"][-2:]
    assert (alias["kind"], mask["kind"]) == ("alias", "mask")
    assert evidence[alias["evidence"][0]]["scope"] == "RETROSPECTIVE"
    assert evidence[mask["evidence"][0]]["kind"] == "policy"
    assert all(e["sha256"] == digest(d) for e in evidence.values())
    mask["inputs"].append("change")
    assert d == original


def test_cycle_group_compaction_avoids_self_loops():
    group = ["x", "y", "z"]
    c = from_catalog(catalog(*(field(k) for k in group), relations=[
        declaration("common_cycle_mean_weak_increment_correlation", "observed", group, group)]))
    r = c["relations"][-1]
    assert r["kind"] == "association"
    assert r["inputs"] == ["x"] and r["outputs"] == ["y", "z"]


def test_proposed_transfer_remains_unconfirmed():
    c = from_catalog(catalog(field("ambient", "热边界", "°C"), field("speed", "机械工况", "rpm"),
                             field("end", "部件温度", "°C"), relations=[
                                 declaration("thermal_boundary_and_loss_proxy", "literature_informed_hypothesis",
                                             ["ambient", "speed"], ["end"])]))
    r = c["relations"][-1]
    assert r["kind"] == "transfer"
    ev, = [e for e in c["evidence"] if e["id"] in r["evidence"]]
    assert (ev["kind"], ev["scope"]) == ("hypothesis", "PROPOSED")


def test_command_candidate_isolated_to_declared_source():
    d = catalog(field("MPG", "开关量", "0/1"), field("TP3"), field("COMP", "开关量", "0/1"))
    assert all(r["kind"] == "measures" for r in from_catalog(d)["relations"])
    c = from_catalog({**d, "data": "https://doi.org/10.24432/C5VW3R"})
    r = c["relations"][-1]
    assert c["channels"][0]["role"] == "command"
    assert r["kind"] == "control" and r["outputs"] == ["COMP"]
    assert next(e["scope"] for e in c["evidence"] if e["id"] in r["evidence"]) == "PROPOSED"


def heat():
    return catalog(field("flow", unit="GPM"), field("ret", unit="°F"),
                   field("supply", unit="°F"), field("load", "derived", "W"),
                   relations=[declaration("derived_heat_balance_verify_unit_and_sign",
                                          "published_point_dictionary", ["flow", "ret", "supply"], ["load"])])


def test_heat_order_and_role():
    c = from_catalog(heat())
    r = c["relations"][-1]
    assert r["inputs"] == ["flow", "ret", "supply"]
    assert r["kind"] == "derives" and c["channels"][-1]["use"] == "exclude"
    assert r["formula"] == dict(op="water_heat", sign=1, rho_kg_m3=1000.0, cp_j_kg_k=4184.0)


@pytest.mark.parametrize("mutate", [
    lambda e: e["channels"][0].update(unit="W"),
    lambda e: e["channels"][-1].update(role="sensor"),
    lambda e: e["relations"][0].update(basis="observed"),
    lambda e: e["relations"][0].update(relation="new_physical_fact"),
    lambda e: e["relations"][0].update(outputs=["unmapped"]),
    lambda e: e["relations"][0].update(executable="pass"),
    lambda e: e["channels"][0].update(nominal_export_hz=float("inf")),
    lambda e: e["channels"][0].update(nominal_export_hz=False),
    lambda e: e["channels"][0].update(id="RET"),
    lambda e: e.update(exclude=["FLOW"]),
    lambda e: e.update(mask_together=[["flow", "unknown"]]),
    lambda e: e.update(topology="not_a_path_to_open"),
    lambda e: e.update(extra=True),
])
def test_reject_bad_catalog_or_formula(mutate):
    d = heat()
    mutate(d)
    with pytest.raises(ValueError):
        from_catalog(d)


def shared():
    d = catalog(field("point", owners="unit2|unit1", brick_class="Pressure_Sensor"), topology="metadata.json")
    nodes = [dict(id=k, kind="entity", brick_class="Equipment") for k in ("group", "unit1", "unit2")]
    nodes.append(dict(id="point", kind="point", brick_class="Pressure_Sensor"))
    edges = [dict(source="group", predicate="hasPart", target=k) for k in ("unit1", "unit2")]
    edges += [dict(source=k, predicate="hasPoint", target="point") for k in ("unit1", "unit2")]
    return d, dict(schema="phm.brick-projection.v1", source="model.ttl", nodes=nodes, edges=edges)


def test_shared_point_is_one_node_and_two_ownership_relations():
    d, t = shared()
    c = from_catalog(d, t)
    assert len(c["channels"]) == 1 and len(c["entities"]) == 3
    assert [r["kind"] for r in c["relations"]] == ["contains", "contains", "measures", "measures"]
    assert len(c["evidence"]) == 1 and c["evidence"][0]["sha256"] == digest(t)


@pytest.mark.parametrize("mutate", [
    lambda t: t["nodes"].pop(),
    lambda t: t["nodes"][-1].update(brick_class="Mismatch"),
    lambda t: t["nodes"].append(t["nodes"][0]),
    lambda t: t["edges"].pop(),
    lambda t: t["edges"].append(t["edges"][0]),
    lambda t: t["edges"][0].update(predicate="hasPoint"),
    lambda t: t["edges"][0].update(source="missing"),
    lambda t: t["edges"][0].update(source="point"),
    lambda t: t["edges"][0].update(predicate="flowsThrough"),
    lambda t: t["edges"].append(dict(source="unit1", predicate="hasPart", target="group")),
    lambda t: t.update(schema="other"),
])
def test_reject_topology_drift(mutate):
    d, t = shared()
    mutate(t)
    with pytest.raises(ValueError):
        from_catalog(d, t)
