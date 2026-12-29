"""Component expansion, native table/sequence execution, and graph cost checks."""
from copy import deepcopy
import json
import math

import pytest

torch = pytest.importorskip("torch")
from phm_design import graph as dag
from phm_design.composition.compiler import analyze, build, estimate_bytes
from phm_design.composition.protocol import default_components
from phm_design.io import digest
from phm_design.models import Shape


def _cards(layout="sequence", outputs=3, channels=2, steps=8):
    columns = [dict(name=f"s{i}", modality="sensor", unit="1", available_at_decision=True)
               for i in range(channels)]
    inputs = dict(layout=layout, channels=columns)
    if layout == "sequence":
        inputs.update(time_field="utc", window_samples=steps)
        for ch in columns:
            ch.update(sampling_hz=4)
    task = dict(target="score", definition="lab measurement", label_source="lab")
    if outputs == 1:
        task.update(kind="regression", unit="mm")
        metric = "mae"
    else:
        task.update(kind="classification", labels=[f"X{i}" for i in range(outputs)])
        metric = "worst_recall_specificity" if outputs == 2 and layout == "sequence" else "macro_f1"
    return {
        "data": dict(schema="phm.autogen.data.v1", project_id="example",
                     asset=dict(type_id="example", family="examples"), input=inputs,
                     data=dict(origin="synthetic", license="test", split="physical_group",
                               embargo_seconds=0)),
        "task": dict(schema="phm.autogen.task.v1", task=task, objective=dict(metric=metric)),
        "components": default_components(),
        "strategy": dict(schema="phm.autogen.strategy.v1", mode="initial", optimizer="adam",
                         learning_rate=0.01, steps=2, max_candidates=8, max_nodes=32,
                         max_parameters=100000, max_macs=10**9, max_memory_mb=128,
                         max_fit_seconds=60, seed=42, max_depth=4, allow_parallel=True),
    }


def _network(*items):
    nodes = []
    for i, step in enumerate(items):
        if isinstance(step, tuple):
            op, *refs = step
        else:
            op, refs = step, ["input" if not i else f"n{i-1}"]
        nodes.append(dict(id=f"n{i}", component=op, inputs=refs))
    return dict(schema="phm.autogen.network.v1", nodes=nodes, output=nodes[-1]["id"])


def _recipe(cards, role, name, nodes):
    entry = next(c for c in cards["components"]["items"] if c["role"] == role)
    cards["components"]["items"].append({**entry, "id": name, "nodes": nodes})


def _op(op, *inputs, **args):
    return dict(op=op, inputs=list(inputs) or ["x0"], args=args)


@pytest.mark.parametrize("layout,outputs,path", [
    ("sequence", 1, ["mean", "head"]),
    ("sequence", 2, ["stats", "head"]),
    ("sequence", 3, ["delta", "conv", "mean", "dense", "head"]),
    ("sequence", 4, ["attention", "tcn", "last", "head"]),
    ("sequence", 5, ["mean", ("last", "input"), ("gate", "n0", "n1"), "head"]),
    ("sequence", 2, ["mean", ("last", "input"), ("add", "n0", "n1"), "head"]),
    ("sequence", 2, ["mean", ("stats", "input"), ("concat", "n0", "n1"), "head"]),
    ("tabular", 1, ["dense", "head"]),
    ("tabular", 2, ["dense", ("concat", "input", "n0"), "head"]),
    ("tabular", 3, ["head"]),
])
def test_execution_and_gradient_match_audited_graph(layout, outputs, path):
    cards, graph = _cards(layout, outputs), _network(*path)
    before = deepcopy((cards, graph))
    spec = analyze(cards, graph)
    assert spec["spec_sha256"] == digest({k: v for k, v in spec.items() if k != "spec_sha256"})
    assert spec["graph_sha256"] == digest(graph)
    assert (cards, graph) == before
    assert spec == json.loads(json.dumps(spec, allow_nan=False))
    assert spec["output_shape"] == ["B", outputs]
    assert spec["input_shape"] == (["B", 8, 2] if layout == "sequence" else ["B", 2])
    assert spec["primitive_count"] == len(spec["expanded"]["nodes"])
    assert spec["parameters"] == sum(n["parameters"] for n in spec["nodes"])
    assert spec["macs"] == sum(n["macs"] for n in spec["nodes"])
    assert spec["macs"] == sum(n["macs"] for n in spec["primitive_nodes"])
    observed = {}

    def capture(name):
        def hook(module, inputs, output):
            observed[name] = list(output.shape)

        return hook

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        model = build(cards, graph)
        for key, operator in model.operators.items():
            operator.register_forward_hook(capture(key))
        x = torch.randn(4, *spec["input_shape"][1:], requires_grad=True)
        y = model(x)
        assert list(y.shape) == [4, outputs]
        assert sum(p.numel() for p in model.parameters()) == spec["parameters"]
        assert set(model.head_parameter_names) <= set(dict(model.named_parameters()))
        assert len(model.head_parameter_names) == 2
        y.square().mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        for node in spec["primitive_nodes"]:
            assert observed[node["id"]] == [4, *node["shape"][1:]]
        assert spec["output_bytes"] == 4 * sum(math.prod(shape[1:]) for shape in observed.values())
        if layout == "sequence" and outputs > 1:
            # Same primitives and RNG order as the original fixed-window DAG.
            old = dag.analyze_graph(Shape(8, 2, outputs), spec["expanded"])
            assert old["parameter_count"] == spec["parameters"]
            assert old["multiply_accumulate_estimate_per_case"] == spec["macs"]
            torch.manual_seed(31)
            reference = dag.GraphNetwork(Shape(8, 2, outputs), spec["expanded"])
            torch.testing.assert_close(model.eval()(x), reference.eval()(x), rtol=0, atol=0)


def test_custom_readout_and_multi_layer_head_use_component_local_identifiers():
    cards = _cards()
    _recipe(cards, "readout", "trend", [
        _op("mean"), _op("tail_mean", window=4), _op("concat", "n0", "n1"),
    ])
    _recipe(cards, "head", "mlp", [
        _op("linear", width=4), _op("relu", "n0"), _op("linear", "n1", width="$outputs"),
    ])
    graph = _network("conv", "trend", "mlp")
    spec = analyze(cards, graph)
    assert [n["shape"] for n in spec["nodes"]] == [["B", 8, 6], ["B", 12], ["B", 3]]
    assert spec["nodes"][1]["primitive_ids"] == ["n2", "n3", "n4"]
    assert spec["expanded"]["nodes"][4]["inputs"] == ["n2", "n3"]
    assert spec["depth"] == 1
    assert spec["parameters"] == (2 * 3 + 1) * 6 + 13 * 4 + 5 * 3
    model = build(cards, graph)
    assert set(model.head_parameter_names) == {
        f"operators.n{i}.{key}" for i in (5, 7) for key in ("weight", "bias")}
    assert tuple(model(torch.randn(3, 8, 2)).shape) == (3, 3)
    cards["strategy"]["allow_parallel"] = False
    with pytest.raises(ValueError, match="PARALLEL"):
        analyze(cards, graph)
    assert analyze(cards, _network("stats", "head"))["fusions"] == 0


def test_parallel_instances_have_independent_parameters():
    cards = _cards()
    cards["strategy"]["max_depth"] = 1
    graph = _network("conv", "mean", ("conv", "input"), "last", ("add", "n1", "n3"), "head")
    assert analyze(cards, graph)["depth"] == 1
    model = build(cards, graph)
    a, b = model.operators["n0"].conv.weight, model.operators["n3"].conv.weight
    assert a.data_ptr() != b.data_ptr()


def test_analysis_identity_ignores_learning_options_but_commits_resolved_expansion():
    cards, graph = _cards(), _network("conv", "stats", "head")
    spec = analyze(cards, graph)
    cards["strategy"].update(mode="transfer", trainable="head", parent_sha256="a" * 64,
                             optimizer="sgd", seed=99, steps=5)
    assert analyze(cards, graph) == spec
    conv = next(i for i in cards["components"]["items"] if i["id"] == "conv")
    conv["nodes"][0]["args"]["width"] = 7
    changed = analyze(cards, graph)
    assert changed["graph_sha256"] == spec["graph_sha256"]
    assert changed["spec_sha256"] != spec["spec_sha256"]
    assert spec["expanded"]["nodes"][0]["args"]["width"] == 6
    graph["nodes"][0]["component"] = "tcn"
    assert spec["graph"]["nodes"][0]["component"] == "conv"


@pytest.mark.parametrize("path,reason", [
    (["dense", "head"], "LAYOUT"),
    (["mean", "conv", "head"], "LAYOUT"),
    (["mean", "head", "head"], "TERMINAL_HEAD"),
    (["mean", "dense"], "TERMINAL_HEAD"),
    (["mean", "unknown"], "UNKNOWN_COMPONENT"),
    (["stats", ("last", "input"), ("gate", "n0", "n1"), "head"], "SHAPE_MISMATCH"),
    (["mean", ("last", "input"), ("add", "n0", "n1"), ("gate", "n2", "n1"), "head"],
     "FUSION_LIMIT"),
    (["conv", "mean", ("dense", "n0", "n1"), "head"], "LAYOUT"),
])
def test_incompatible_wiring(path, reason):
    with pytest.raises(ValueError, match=reason):
        analyze(_cards(), _network(*path))


@pytest.mark.parametrize("ref", ["n0", "n10", "missing"])
def test_fast_search_still_checks_graph(ref):
    with pytest.raises(ValueError, match="REFERENCE"):
        analyze(_cards(), _network(("mean", ref), "head"), validated=True)


@pytest.mark.parametrize("key,value,reason", [
    ("max_depth", 1, "DEPTH"),
    ("max_nodes", 5, "COUNT"),
    ("max_macs", 1, "MAC"),
    ("max_parameters", 1, "PARAMETER"),
])
def test_resource_limits_apply_to_expanded_program(key, value, reason):
    cards = _cards()
    graph = _network("conv", "stats", "dense", "head")
    spec = analyze(cards, graph)
    assert spec["primitive_count"] == 6
    cards["strategy"][key] = value
    with pytest.raises(ValueError, match=reason):
        build(cards, graph)


def test_attention_workspace_and_batch_memory_estimate():
    cards = _cards(steps=128)
    graph = _network("attention", "mean", "head")
    spec = analyze(cards, graph)
    assert spec["workspace_bytes"] >= 4 * 2 * 128**2
    assert estimate_bytes(spec, 10) > estimate_bytes(spec, 1) > 1024**2
    with pytest.raises(ValueError):
        estimate_bytes(spec, 0)
    cards["strategy"]["max_memory_mb"] = 1
    with pytest.raises(ValueError, match="MEMORY"):
        build(cards, graph)


def test_static_degenerate_and_time_bound_checks():
    cards = _cards(channels=1)
    _recipe(cards, "feature", "nrm", [_op("norm")])
    _recipe(cards, "readout", "tooLong", [_op("tail_mean", window=9)])
    _recipe(cards, "encoder", "one", [_op("res_tcn", width=1, kernel=3, dilation=1)])
    for path in [("one", "last", "head"), ("mean", "nrm", "head")]:
        with pytest.raises(ValueError, match="DEGENERATE"):
            analyze(cards, _network(*path))
    with pytest.raises(ValueError, match="tail_mean_window"):
        analyze(cards, _network("tooLong", "head"))


def test_reject_nonfinite_or_wrong_type_or_shape():
    model = build(_cards(), _network("last", "head"))
    for invalid in (torch.ones(1, 8, 2, dtype=torch.double), torch.empty(0, 8, 2),
                    torch.ones(3, 2, 8), torch.ones(2), torch.zeros(()),
                    torch.full((2, 8, 2), float("nan"))):
        with pytest.raises(ValueError):
            model(invalid)
    with torch.no_grad():
        next(model.parameters()).fill_(float("inf"))
    with pytest.raises(ValueError, match="NONFINITE_OUTPUT"):
        model(torch.ones(1, 8, 2))


@pytest.mark.parametrize("encoder", ["delta", "conv", "tcn"])
def test_prefix_independent_of_later_samples_for_causal_encoders(encoder):
    cards = _cards(steps=20)
    graph = _network(encoder, "mean", "head")
    spec = analyze(cards, graph)
    model = build(cards, graph).eval()
    boundary = model.operators[spec["nodes"][0]["primitive_ids"][-1]]
    encoded = []
    boundary.register_forward_hook(lambda *args: encoded.append(args[-1].detach().clone()))
    x = torch.linspace(-1, 1, 40).reshape(1, 20, 2)
    model(x)
    x[:, 13:] += 100
    model(x)
    torch.testing.assert_close(encoded[0][:, :13], encoded[1][:, :13], rtol=0, atol=0)


def test_native_table_custom_residual_and_state_restore():
    cards = _cards(layout="tabular", outputs=1)
    _recipe(cards, "feature", "residual", [
        _op("norm"), _op("linear", "n0", width=2),
        _op("tanh", "n1"), _op("add", "x0", "n2"),
    ])
    graph = _network("residual", "head")
    spec = analyze(cards, graph)
    assert spec["parameters"] == 4 + 6 + 3
    assert spec["input_shape"] == ["B", 2] and spec["output_shape"] == ["B", 1]
    model = build(cards, graph)
    restored = build(cards, json.loads(json.dumps(graph)))
    restored.load_state_dict(model.state_dict())
    batch = torch.tensor([[1., -2.], [3., 4.]])
    torch.testing.assert_close(model(batch), restored(batch), atol=0, rtol=0)


def test_limits_are_inclusive_and_rechecked_when_building():
    cards, graph = _cards(), _network("conv", "last", "dense", "head")
    spec = analyze(cards, graph)
    strategy = cards["strategy"]
    strategy.update(max_parameters=spec["parameters"], max_nodes=spec["primitive_count"],
                    max_depth=spec["depth"], max_macs=spec["macs"])
    assert analyze(cards, graph) == spec
    strategy["max_parameters"] -= 1
    with pytest.raises(ValueError, match="PARAMETER_BUDGET"):
        build(cards, graph)


def test_reject_oversized_intermediate_even_if_head_is_small():
    cards = _cards(channels=128, steps=4096)
    _recipe(cards, "encoder", "overwide", [
        _op("difference"), _op("relu"), _op("concat", "x0", "n0", "n1"),
        _op("linear", "n2", width=4),
    ])
    with pytest.raises(ValueError, match="TENSOR_BUDGET"):
        analyze(cards, _network("overwide", "mean", "head"))
