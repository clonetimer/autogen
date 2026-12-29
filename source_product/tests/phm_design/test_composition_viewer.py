"""Offline viewer serialization, graph identity and branch layout."""
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from phm_design.io import digest
from scripts.render_composition import main, render


@pytest.fixture
def fixture():
    cards = {
        "data": {"project_id": "workbench", "input": {"layout": "tabular", "channels": []}},
        "task": {"task": {"kind": "regression", "definition": "估计外径", "unit": "mm"},
                 "objective": {"metric": "mae"}},
        "strategy": {"mode": "initial", "max_fit_seconds": 2.0},
        "components": {"items": []},
    }
    raw = [{"id": "n0", "component": "dense", "inputs": ["input"]},
           {"id": "n1", "component": "gate", "inputs": ["input", "n0"]},
           {"id": "n2", "component": "head", "inputs": ["n1"]}]
    graph = {"schema": "phm.autogen.network.v1", "nodes": raw, "output": "n2"}
    graph_hash = digest(graph)
    spec = {"graph": graph, "graph_sha256": graph_hash, "input_shape": ["B", 8],
            "nodes": [{**n, "role": role, "shape": ["B", width]} for n, role, width
                      in zip(raw, ("feature", "fusion", "head"), (8, 8, 1), strict=True)]}
    plan = {"candidates": [spec], "cards_sha256": digest(cards), "records": 20, "devices": 2,
            "excluded": [{"reason": "DOMAIN_LIMIT", "count": 3, "example": graph}]}
    plan["plan_sha256"] = digest(plan)
    report = {"plan_sha256": plan["plan_sha256"], "selected_graph_sha256": graph_hash,
              "candidates": [{"graph_sha256": graph_hash, "worst_score": 0.7, "macro_score": 0.6,
                              "folds": [{"physical_id": "A", "score": 0.7, "raw": "omit-me"}]}],
              "weights": "omit-me"}
    return cards, plan, report


def _payload(page):
    return json.loads(re.search(r'<script type="application/json" id="seed">(.*?)</script>',
                                page).group(1))


def test_offline_safe_downloads_match_inputs_and_scores_are_minimal(fixture):
    cards, plan, report = fixture
    before = deepcopy(fixture)
    page = render(cards, plan, report)
    assert fixture == before
    assert "connect-src 'none'" in page and ".innerHTML" not in page
    assert not re.search(r"<(?:script|link|iframe|img)\b[^>]*(?:src|href)=", page, re.I)
    assert "omit-me" not in page
    seed = _payload(page)
    for kind, raw in seed["cards"].items():
        assert digest(json.loads(raw)) == digest(cards[kind])
    assert digest(json.loads(seed["candidates"][0]["graph"])) == report["selected_graph_sha256"]
    score = seed["review"]["scores"][report["selected_graph_sha256"]]
    assert score["worst"] == 0.7 and score["folds"] == [{"device": "A", "score": 0.7}]


def test_user_text_is_never_markup(fixture):
    cards, plan, _ = fixture
    attack = '</script><img src=x onerror="alert(0)">\u2028'
    cards["task"]["task"]["definition"] = attack
    page = render(cards, {"candidates": plan["candidates"]})
    assert page.count("</script>") == 2 and "<img" not in page
    assert json.loads(_payload(page)["cards"]["task"])["task"]["definition"] == attack


@pytest.mark.parametrize("field", ["cards", "plan", "report", "graph", "scores"])
def test_do_not_present_inconsistent_inputs(fixture, field):
    cards, plan, report = fixture
    if field == "cards":
        cards["data"]["project_id"] = "stale"
    if field == "plan":
        plan["records"] += 1
    if field == "report":
        report["plan_sha256"] = "0" * 64
    if field == "graph":
        plan.pop("plan_sha256")
        plan["candidates"][0]["graph"]["output"] = "n1"
    if field == "scores":
        report["candidates"] *= 2
    with pytest.raises(ValueError, match="VIEWER_"):
        render(cards, plan, report)


def test_standalone_without_backend_or_report(fixture, tmp_path):
    cards, plan, _ = fixture
    for name, value in {**cards, "plan": plan}.items():
        (tmp_path / (name + ".json")).write_text(json.dumps(value), encoding="utf-8")
    out = tmp_path / "new" / "viewer.html"
    script = Path(__file__).resolve().parents[2] / "scripts/render_composition.py"
    args = ["--cards", str(tmp_path), "--plan", str(tmp_path / "plan.json"), "--output", str(out)]
    subprocess.run([sys.executable, "-I", "-S", str(script), *args], cwd=tmp_path, check=True)
    html = out.read_text(encoding="utf-8")
    assert not _payload(html)["review"]
    with pytest.raises(SystemExit):
        main(args)
    assert out.read_text(encoding="utf-8") == html


def test_script_syntax_and_skip_edge_layout(fixture):
    node = shutil.which("node")
    if not node or int(subprocess.check_output(
            [node, "-p", "process.versions.node.split('.')[0]"])) < 18:
        pytest.skip("optional JavaScript checks require Node 18+")
    source = render(*fixture).split("<script>")[1].split("</script>")[0]
    subprocess.run([node, "--check"], input=source, encoding="utf-8", check=True)
    spec = json.dumps(fixture[1]["candidates"][0])
    layout = source.split("function put(")[0]
    tests = """
const assert=require("node:assert/strict");
const rows=layout(spec);
assert.equal(rows.get("input").x,0.5);
assert.equal(rows.get("n0").x,0.75);
assert.equal(rows.get("n1").x,0.5);
assert.equal(rows.get("n2").row,3);
assert.equal(route(spec),"(输入 ∥ dense) → gate → head");
"""
    subprocess.run([node], input=layout + "\nconst spec=" + spec + ";\n" + tests,
                   encoding="utf-8", check=True)
