"""The semantic matching surface is the executed graph, never a component name."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from phm_design.composition import default_components, plan
from phm_design.composition.protocol import _check
from phm_design.io import digest
from phm_design.semantics.capability import CAPABILITIES, capabilities, capability_schema, trace


def _cards(count=1, layout="sequence"):
    channels = [dict(name=f"s{i}", modality="reading", unit="1", available_at_decision=True)
                for i in range(count)]
    inputs = dict(channels=channels, layout=layout)
    if layout == "sequence":
        inputs.update(time_field="utc", window_samples=8)
        for channel in channels:
            channel["sampling_hz"] = 4
    return {
        "data": dict(schema="phm.autogen.data.v1", project_id="demo",
                     asset=dict(type_id="test", family="machinery"), input=inputs,
                     data=dict(origin="synthetic", license="test", split="physical_group", embargo_seconds=0)),
        "task": dict(schema="phm.autogen.task.v1",
                     task=dict(kind="regression", target="y", definition="end", label_source="lab", unit="g"),
                     objective=dict(metric="mae")),
        "components": default_components(),
        "strategy": dict(schema="phm.autogen.strategy.v1", mode="initial", optimizer="adam",
                         learning_rate=0.01, steps=2, max_candidates=6, max_nodes=32,
                         max_parameters=100000, max_macs=10**9, max_memory_mb=128,
                         max_fit_seconds=60, seed=42, max_depth=4, allow_parallel=True),
    }


def _graph(*path):
    nodes = []
    for i, step in enumerate((*path, "head")):
        if isinstance(step, tuple):
            component, *refs = step
        else:
            component, refs = step, ["input" if not i else f"n{i-1}"]
        nodes.append(dict(id=f"n{i}", component=component, inputs=refs))
    return dict(schema="phm.autogen.network.v1", nodes=nodes, output=nodes[-1]["id"])


def _trace(cards, *path):
    pytest.importorskip("torch")
    from phm_design.composition.compiler import analyze
    spec = analyze(cards, _graph(*path))
    before = deepcopy(spec)
    result = trace(spec)
    assert spec == before
    assert result == json.loads(json.dumps(result, allow_nan=False))
    assert result["spec_sha256"] == spec["spec_sha256"]
    assert result["provides"] == result["nodes"][-1]["provides"] == sorted(set(result["provides"]))
    assert result["evidence"] == "STRUCTURAL_ONLY"
    for node, instance in zip(result["nodes"], spec["nodes"], strict=True):
        for key in ("id", "component", "role", "inputs", "shape"):
            assert node[key] == instance[key]
        assert node["risks"] and node["operations"]
        assert set(node["provides"]) <= set(CAPABILITIES)
    return result


def test_cards_are_self_contained_without_training_framework():
    src = Path(__file__).resolve().parents[2] / "src"
    subprocess.run([sys.executable, "-I", "-S", "-c",
                    "import sys;sys.path.insert(0,sys.argv[1]);"
                    "from phm_design.semantics.capability import capabilities;"
                    "from phm_design.composition import default_components;"
                    "assert len(capabilities(default_components())['items'])==12;"
                    "assert 'torch' not in sys.modules", str(src)], check=True)


def test_catalog_is_closed_and_pinned_to_primitives():
    catalog = default_components()
    before = deepcopy(catalog)
    document = capabilities(catalog)
    assert catalog == before
    assert document["components_sha256"] == digest(catalog)
    assert tuple(document["definitions"]) == CAPABILITIES
    assert document["dtype"] == "float32" and document["state"] == "window_only"
    assert document["mask"] == "none"
    assert document["assumptions"] and document["evidence"] == "STRUCTURAL_ONLY"
    _check(document, capability_schema(), "/catalog")
    for item, recipe in zip(document["items"], catalog["items"], strict=True):
        assert item["component_sha256"] == digest(recipe)
        assert item["operations"] == [n["op"] for n in recipe["nodes"]]
        assert item["mechanisms"] and item["axes"] and item["risks"]
        assert item["recipe"] == recipe["nodes"]
        assert len(item["operator_risks"]) == len(recipe["nodes"])
    document["items"][0]["recipe"].clear()
    document["items"][0]["inputs"].clear()
    document["definitions"].clear()
    assert catalog == before
    assert capabilities(catalog)["definitions"]
    catalog["items"][0]["provides"] = ["local_order"]
    with pytest.raises(ValueError, match="UNKNOWN"):
        capabilities(catalog)


@pytest.mark.parametrize("path,tags", [
    (("mean",), ["level"]),
    (("last",), ["last_value"]),
    (("stats",), ["dispersion", "extrema", "last_value", "level", "net_change"]),
    (("conv", "mean"), ["local_order"]),
    (("tcn", "last"), ["local_order"]),
    (("attention", "mean"), ["global_context"]),
    (("attention", "stats"), ["global_context"]),
    (("delta", "last"), ["local_order"]),
    (("delta", "mean"), ["net_change"]),
    (("delta", "stats"), ["local_order", "net_change"]),
    (("delta", "mean", "dense"), ["net_change"]),
])
def test_distinguish_raw_statistics_from_statistics_of_derived_features(path, tags):
    assert _trace(_cards(), *path)["provides"] == tags


@pytest.mark.parametrize("layout,path,count,expected", [
    ("tabular", (), 2, ["level", "tabular_value"]),
    ("tabular", ("dense",), 2, ["channel_interaction", "level", "tabular_value"]),
    ("tabular", ("dense",), 1, ["level", "tabular_value"]),
    ("sequence", ("mean", "dense"), 2, ["channel_interaction", "level"]),
    ("sequence", ("conv", "mean"), 1, ["local_order"]),
    ("sequence", ("conv", "mean"), 2, ["channel_interaction", "local_order"]),
    ("sequence", ("attention", "mean"), 2, ["channel_interaction", "global_context"]),
])
def test_mixing_is_not_automatic_with_a_wide_hidden_layer(layout, path, count, expected):
    assert _trace(_cards(count, layout), *path)["provides"] == expected


@pytest.mark.parametrize("fusion", ["concat", "add", "gate"])
def test_trace_tracks_actual_edges_not_preceding_siblings(fusion):
    result = _trace(_cards(2), "delta", "mean", ("last", "input"), (fusion, "n1", "n2"))
    delta, mean, last, combine, head = result["nodes"]
    assert delta["gained"] == mean["dropped"] == ["local_order"]
    assert mean["gained"] == ["net_change"]
    assert any("末减首" in risk for risk in mean["risks"])
    assert last["provides"] == ["last_value"]
    assert not last["dropped"]
    assert combine["gained"] == (["channel_interaction"] if fusion == "gate" else [])
    assert combine["provides"] == head["provides"] == sorted(
        ["last_value", "net_change", *combine["gained"]])


@pytest.mark.parametrize("kernel,dilation,adjacent", [(1, 1, False), (3, 4, False), (3, 1, True)])
def test_kernel_and_dilation_override_display_name(kernel, dilation, adjacent):
    cards = _cards()
    convolution = next(it for it in cards["components"]["items"] if it["id"] == "conv")
    convolution["id"] = "adjacent_expert"
    convolution["nodes"][0]["args"].update(kernel=kernel, dilation=dilation)
    document = capabilities(cards["components"])
    item = next(it for it in document["items"] if it["id"] == "adjacent_expert")
    assert ("local_order" in item["provides"]) == adjacent
    assert ("local_order" in _trace(cards, "adjacent_expert", "mean")["provides"]) == adjacent
    convolution["nodes"].pop()  # An affine filter plus a mean can collapse pair structure.
    assert not _trace(cards, "adjacent_expert", "mean")["provides"]


@pytest.mark.parametrize("window,expected", [(1, ["last_value"]), (4, []), (8, ["level"])])
def test_tail_pooling_is_bound_to_the_observed_window(window, expected):
    c = _cards()
    c["components"]["items"][0]["nodes"] = [
        dict(op="tail_mean", inputs=["x0"], args={"window": window})]
    assert _trace(c, "mean")["provides"] == expected


def test_user_macro_preserves_only_joined_paths():
    c = _cards()
    c["components"]["items"][0]["nodes"] = [
        dict(op="mean", inputs=["x0"], args={}),
        dict(op="difference", inputs=["x0"], args={}),
        dict(op="last", inputs=["n1"], args={}),
        dict(op="concat", inputs=["n0", "n2"], args={})]
    item = capabilities(c["components"])["items"][0]
    assert item["provides"] == _trace(c, "mean")["provides"] == ["level", "local_order"]
    assert item["axes"] == ["branch", "time"]


def test_same_shape_permutation_falsifies_order_claim_for_collapsed_difference():
    torch = pytest.importorskip("torch")
    from phm_design.composition.compiler import build
    cards = _cards()
    # Permute only interior samples. First, last and the multiset stay the same.
    x = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 6, 5, 7]],
                     dtype=torch.float32).unsqueeze(-1)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(19)
        for path in (("delta", "mean"), ("stats",), ("attention", "mean")):
            model = build(cards, _graph(*path)).eval()
            a, b = model(x)
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
        model = build(cards, _graph("delta", "last")).eval()
        model.operators["n2"].weight.fill_(1)
        a, b = model(x)
        assert not torch.allclose(a, b)


def test_trace_can_follow_the_shortlist_and_rejects_stale_expansions():
    pytest.importorskip("torch")
    candidate = plan(_cards())["candidates"][0]
    assert "estimated_train_bytes" in candidate
    assert trace(candidate)["spec_sha256"] == candidate["spec_sha256"]
    candidate["primitive_nodes"][0]["op"] = "difference"
    with pytest.raises(ValueError, match="SPEC_CHANGED"):
        trace(candidate)
    with pytest.raises(ValueError, match="COMPILED_NETWORK_REQUIRED"):
        trace(candidate["graph"])
