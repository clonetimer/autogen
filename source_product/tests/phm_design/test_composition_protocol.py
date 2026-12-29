"""Independent documents, cross-document semantics and declarative component macros."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from examples.design_input.make_bundles import make_bundles
from phm_design.composition.protocol import (
    default_components, schemas, validate_cards, validate_document,
)


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    root = tmp_path_factory.mktemp("protocol") / "cases"
    make_bundles(root)
    return root


def _cards(folder):
    """Split only the V6 fields owned by the composition contract."""
    v6 = json.loads((folder / "contract.json").read_bytes())
    for channel in v6["input"]["channels"]:
        channel.pop("statistic", None)
        channel.pop("scale_floor", None)
    return {
        "data": {"schema": "phm.autogen.data.v1",
                 **{k: v6[k] for k in ("project_id", "asset", "data", "input")}},
        "task": {"schema": "phm.autogen.task.v1", "task": v6["task"], "objective": v6["objective"]},
        "components": default_components(),
        "strategy": dict(schema="phm.autogen.strategy.v1", mode="initial", optimizer="adam",
                         learning_rate=0.01, steps=10, seed=0, max_candidates=8, max_depth=2,
                         max_parameters=4096, max_nodes=24, max_memory_mb=128, max_macs=10**6,
                         max_fit_seconds=10, allow_parallel=True),
    }


def _network():
    return {"schema": "phm.autogen.network.v1", "output": "n3", "nodes": [
        {"id": "n0", "component": "stats", "inputs": ["input"]},
        {"id": "n1", "component": "last", "inputs": ["input"]},
        {"id": "n2", "component": "concat", "inputs": ["n0", "n1"]},
        {"id": "n3", "component": "head", "inputs": ["n2"]},
    ]}


def _extension():
    return {"id": "tail_and_average", "role": "readout", "inputs": ["sequence"], "output": "vector",
            "nodes": [
                {"op": "tail_mean", "inputs": ["x0"], "args": {"window": 3}},
                {"op": "mean", "inputs": ["x0"], "args": {}},
                {"op": "concat", "inputs": ["n0", "n1"], "args": {}},
            ]}


def _change(obj, path, value):
    for part in path[:-1]:
        obj = obj[part]
    obj[path[-1]] = value


def test_documents_independent_and_no_torch_required(samples):
    src = Path(__file__).resolve().parents[2] / "src"
    command = """
import sys, json
sys.path.insert(0, sys.argv[1])
from phm_design.composition.protocol import validate_cards, schemas, default_components
assert len(schemas()) == 5
bundle = json.load(sys.stdin)
assert bundle["components"] == default_components()
validate_cards(bundle)
assert not set(sys.modules).intersection({"torch", "sklearn", "numpy", "jsonschema"})
"""
    subprocess.run([sys.executable, "-I", "-S", "-c", command, str(src)],
                   input=json.dumps(_cards(samples / "pump")).encode(), check=True)


@pytest.mark.parametrize("name", ["sorting", "pump", "quality", "furnace", "life", "pump-update"])
def test_descriptive_documents_can_be_shared_across_tasks(samples, name):
    docs = _cards(samples / name)
    docs["components"]["items"].insert(0, _extension())
    original = deepcopy(docs)
    assert validate_cards(docs) is None
    for k, doc in docs.items():
        assert validate_document(k, doc) is None
    assert docs == original
    validate_document("network", _network())


def test_schemas_and_component_templates_are_fresh():
    a = schemas()
    a["components"]["properties"]["items"]["items"]["allOf"][0]["then"]["properties"]["inputs"]["const"].clear()
    assert a != schemas()
    components = default_components()
    components["items"][0]["inputs"].clear()
    assert default_components()["items"][0]["inputs"] == ["sequence"]
    validate_document("components", default_components())


def test_draft_schemas_and_runtime_agree_on_shape_and_missing_fields(samples):
    validator = pytest.importorskip("jsonschema").Draft202012Validator
    verifiers = {}
    for name, schema in schemas().items():
        validator.check_schema(schema)
        verifiers[name] = validator(schema)
    for case in sorted(samples.iterdir()):
        docs = _cards(case)
        docs["network"] = _network()
        docs["components"]["items"].append(_extension())
        if case.name == "pump-update":
            docs["strategy"].update(mode="transfer", parent_sha256="a" * 64, trainable="head")
        for name, doc in docs.items():
            validate_document(name, doc)
            verifiers[name].validate(doc)
            for key in doc:
                broken = {k: v for k, v in doc.items() if k != key}
                assert not verifiers[name].is_valid(broken)
                with pytest.raises(ValueError, match=key):
                    validate_document(name, broken)


@pytest.mark.parametrize("path,value", [
    (["strategy", "mode"], "transfer"),
    (["strategy", "parent_sha256"], "f" * 64),
    (["strategy", "trainable"], "all"),
    (["strategy", "optimizer"], "exec"),
    (["strategy", "seed"], True),
    (["strategy", "seed"], 2**32),
    (["strategy", "learning_rate"], 0),
    (["strategy", "steps"], 501),
    (["strategy", "max_memory_mb"], 0),
    (["strategy", "max_macs"], 10**9 + 1),
    (["strategy", "max_candidates"], 33),
    (["strategy", "max_nodes"], 65),
    (["strategy", "max_parameters"], 100001),
    (["strategy", "max_depth"], 5),
    (["strategy", "allow_parallel"], 1),
    (["strategy", "max_fit_seconds"], float("inf")),
    (["strategy", "learning_rate"], float("nan")),
    (["data", "input", "channels", 0, "statistic"], "mean"),
    (["data", "input", "channels", 0, "scale_floor"], 1),
    (["data", "input", "channels", 0, "name"], "Pump_State"),
    (["data", "input", "channels", 0, "name"], "ROL E"),
    (["data", "input", "channels", 0, "name"], "label"),
    (["data", "input", "channels", 0, "available_at_decision"], False),
    (["data", "input", "channels", 0, "name"], "TIME_UTC"),
    (["data", "input", "window_samples"], 4097),
    (["data", "data", "embargo_seconds"], 3),
    (["data", "input", "layout"], "tabular"),
    (["task", "task", "labels"], ["normal", "normal"]),
    (["task", "task", "labels"], ["k" + str(i) for i in range(129)]),
    (["task", "task", "healthy_label"], "missing"),
    (["task", "task", "unit"], "kg"),
    (["task", "objective", "metric"], "mae"),
    (["task", "task", "definition"], "\ud800"),
    (["task", "task", "definition"], "  "),
    (["task", "schema"], "phm.autogen.task.v2"),
    (["components", "items", 0, "inputs"], ["vector"]),
    (["components", "items", 0, "output"], "sequence"),
    (["components", "items", 0, "role"], "feature"),
    (["components", "items", 0, "id"], "stats"),
    (["components", "items", 0, "id"], "path/to/file"),
    (["components", "items", 0, "id"], "a" * 49),
    (["components", "items", 0, "nodes", 0, "op"], "vendor.run"),
    (["components", "items", 0, "nodes", 0, "args"], {"code": "run()"}),
    (["components", "items", 0, "nodes", 0, "inputs"], ["x0", "x0"]),
    (["components", "items", 0, "nodes", 0, "inputs"], ["x1"]),
    (["components", "items", 0, "nodes", 0, "inputs"], ["n0"]),
    (["components", "items", 0, "nodes", 0, "op"], "relu"),
    (["components", "items", 3, "nodes", 0, "args", "kernel"], 4),
    (["components", "items", 3, "nodes", 0, "args", "dilation"], 0),
    (["components", "items", 3, "nodes", 0, "args", "width"], "$outputs"),
    (["components", "items", 3, "nodes", 1, "inputs"], ["x0"]),
    (["components", "items", 5, "nodes", 0, "args", "heads"], 3),
    (["components", "items", 7, "nodes", 0, "args", "width"], "$outputs"),
    (["components", "items", 7, "nodes", 0, "args", "width"], 128.0),
    (["components", "items", 8, "nodes", 0, "inputs"], ["x0", "x0"]),
    (["components", "items", -1, "nodes", 0, "args", "width"], 3),
    (["components", "items", -1, "nodes", 0, "args"], {}),
    (["components", "items"], []),
    (["extra"], None),
])
def test_invalid_cells_are_rejected_with_paths(samples, path, value):
    cards = _cards(samples / "pump")
    _change(cards, path, value)
    with pytest.raises(ValueError, match="COMPOSITION_[A-Z_]+: /"):
        validate_cards(cards)


@pytest.mark.parametrize("path,value", [
    (["nodes", 0, "inputs"], ["n0"]),
    (["nodes", 0, "inputs"], ["n1"]),
    (["nodes", 1, "id"], "n2"),
    (["nodes", 0, "id"], "N0"),
    (["nodes", 2, "inputs"], ["n0", "n0"]),
    (["nodes", 2, "inputs"], ["n1"]),
    (["nodes", 2, "inputs"], ["x0"]),
    (["nodes", 2, "share"], "s0"),
    (["output"], "n0"),
    (["output"], "n3\n"),
])
def test_graph_references_are_topological_and_all_nodes_reach_output(path, value):
    graph = _network()
    _change(graph, path, value)
    with pytest.raises(ValueError, match="/network"):
        validate_document("network", graph)


def test_macro_ports_and_dynamic_output_rules():
    ext = _extension()
    doc = {"schema": "phm.autogen.components.v1", "items": [ext]}
    validate_document("components", doc)
    ext["nodes"][1] = {"op": "linear", "inputs": ["x0"], "args": {"width": 8}}
    with pytest.raises(ValueError, match="LAYOUT"):
        validate_document("components", doc)
    ext.update(role="fusion", inputs=["vector", "vector"])
    with pytest.raises(ValueError, match="DEAD_NODE"):
        validate_document("components", doc)


def test_cross_document_rules_and_role_changes(samples):
    merged = _cards(samples / "quality")
    merged["task"] = _cards(samples / "sorting")["task"]
    validate_cards(merged)
    merged["task"] = _cards(samples / "pump")["task"]
    validate_document("task", merged["task"])
    validate_cards(merged)  # A binary task carries its metric across both input layouts.
    mixed = deepcopy(merged)
    mixed["task"]["task"]["labels"].append("THIRD")
    with pytest.raises(ValueError, match="SIZE: /task/task/labels"):
        validate_cards(mixed)
    merged["task"]["objective"]["metric"] = "macro_f1"
    merged["strategy"].update(mode="transfer", parent_sha256="a" * 64, trainable="all")
    validate_cards(merged)
    merged["strategy"]["parent_sha256"] = "A" * 64
    with pytest.raises(ValueError, match="FORMAT"):
        validate_cards(merged)


@pytest.mark.parametrize("selection", [
    "head", "all", ["n0"], ["n2", "n0"], [f"n{i}" for i in range(64)],
])
def test_transfer_can_target_component_instances(samples, selection):
    cards = _cards(samples / "pump")
    policy = cards["strategy"]
    policy.update(mode="transfer", parent_sha256="b" * 64, trainable=selection)
    validate_cards(cards)
    validator = pytest.importorskip("jsonschema").Draft202012Validator(schemas()["strategy"])
    validator.validate(policy)


@pytest.mark.parametrize("selection", [
    [], ["n0", "n0"], ["n-1"], ["n00"], ["n64"], ["n0", 2], ["n0", {}],
    ["n2\n"], "n0", {"n2": True}, [f"n{i}" for i in range(65)],
])
def test_transfer_rejects_invalid_component_selection(samples, selection):
    policy = _cards(samples / "pump")["strategy"]
    policy.update(mode="transfer", parent_sha256="b" * 64, trainable=selection)
    with pytest.raises(ValueError, match="TRAINABLE: /strategy/trainable"):
        validate_document("strategy", policy)
