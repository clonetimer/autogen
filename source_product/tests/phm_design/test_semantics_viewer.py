"""Pretraining review handoff, integrity and offline report boundary."""
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from phm_design.composition.protocol import default_components
from phm_design.io import digest
from phm_design.semantics.capability import capabilities
from scripts.render_semantics import render


def _seal(row):
    r = row["review"]
    r.pop("review_sha256", None)
    r["inputs"] = {k + "_sha256": digest(row[k]) for k in ("cards", "observations", "needs")}
    r["review_sha256"] = digest(r)
    return row


def _example(status="READY"):
    cards = {
        "components": default_components(),
        "data": {"project_id": "unit_example", "data": {"origin": "synthetic"}},
        "task": {"task": {"kind": "regression", "definition": "估计浓度", "label_source": "化验"}},
        "strategy": {"learning_rate": 0.03, "max_fit_seconds": 15.0},
    }
    obs = dict(sources=[], bindings=[], as_of_utc="2026-06-10T00:00:00Z", adapter="v7",
               label=dict(source="assay", field="target", verification="confirmed"))
    needs = dict(target="iron", decision="估计含量", action="安排复测",
                 horizon_s=0, decision_delay_s=1.0,
                 requirements=[dict(id="r1", information="tabular_value", channels=["level"],
                                    min_samples=1, min_hz=0, rationale="化验", priority="required")])
    issue = dict(severity="BLOCK", path="/label", code="WEAK", detail="缺确认", action="请复核")
    candidate = dict(graph_sha256="f" * 64, parameters=12, macs=10, components=["head"],
                     provides=["tabular_value"], weights="omit-hidden",
                     matches=[dict(id="r1", information="tabular_value", met=True, priority="required")])
    review = dict(schema="phm.autogen.semantic-review.v1", status=status,
                  issues=[issue] if status == "BLOCKED" else [],
                  intake=None, profile=None, search=None, production_approved=False)
    if status == "READY":
        review.update(intake={"reference_hashes": ["omit-hidden"]},
                      profile=dict(records=20, devices=2, channels=[], raw="omit-hidden"),
                      search=dict(evaluated_graphs=9, feasible_graphs=5, compatible_graphs=3,
                                  candidates=[candidate]))
    return _seal(dict(cards=cards, observations=obs, needs=needs, review=review))


def _seed(page):
    return json.loads(re.search(r'<script type="application/json" id="seed">(.*?)</script>',
                                page).group(1))


def test_offline_read_only_report_downloads_preserve_digests():
    rows = {"inspection": _example(), "weak": _example("BLOCKED"), "10": _example("NEEDS_SAMPLES")}
    before = deepcopy(rows)
    page = render(rows)
    assert rows == before
    assert "connect-src 'none'" in page and ".innerHTML" not in page
    assert not re.search(r"<(?:script|link|img|iframe)\b[^>]*(?:src|href)=", page, re.I)
    assert "omit-hidden" not in page
    cases = _seed(page)
    assert [c["id"] for c in cases] == list(rows)
    for displayed in cases:
        original = rows[displayed["id"]]
        docs = {k: json.loads(v) for k, v in displayed["documents"].items()}
        assert len(docs) == 7
        for name, card in original["cards"].items():
            assert digest(docs[name]) == digest(card)
        for name in ("observations", "needs"):
            assert digest(docs[name]) == digest(original[name])
        assert docs["capabilities"] == capabilities(original["cards"]["components"])
    assert cases[0]["review"]["search"]["candidates"][0]["matches"][0]["met"]
    assert cases[1]["review"]["issues"][0]["action"] == "请复核"
    assert cases[2]["review"]["status"] == "NEEDS_SAMPLES"


def test_descriptions_and_errors_are_not_html():
    row = _example("BLOCKED")
    malicious = '</script><img src=x onerror="alert(1)">\u2028&'
    row["needs"]["action"] = malicious
    row["review"]["issues"][0]["detail"] = malicious
    page = render({malicious: _seal(row)})
    assert page.count("</script>") == 2 and "<img" not in page
    item, = _seed(page)
    assert item["id"] == item["review"]["issues"][0]["detail"] == malicious
    assert json.loads(item["documents"]["needs"])["action"] == malicious


@pytest.mark.parametrize("key", ["cards", "observations", "needs", "review"])
def test_drift_between_review_and_declarations_is_rejected(key):
    case = _example()
    case[key]["changed"] = "after review"
    with pytest.raises(ValueError, match="VIEWER_"):
        render({"example": case})


@pytest.mark.parametrize("field,value", [("status", "BLOCKED"), ("status", "PRODUCTION"),
                                         ("production_approved", True)])
def test_no_silent_upgrade_or_contradictory_status(field, value):
    case = _example()
    case["review"][field] = value
    with pytest.raises(ValueError, match="VIEWER_REVIEW_STATUS"):
        render({"example": _seal(case)})


def test_no_empty_report():
    with pytest.raises(ValueError, match="VIEWER_NO_CASES"):
        render({})


def test_missing_label_has_an_explicit_empty_state():
    row = _example("BLOCKED")
    row["observations"]["label"] = None
    page = render({"example": _seal(row)})
    assert "未提供标签来源" in page
    assert json.loads(_seed(page)[0]["documents"]["observations"])["label"] is None


def test_page_is_portable_without_training_backend():
    args = [sys.executable, "-S", "-c", "import sys;sys.path.insert(0, 'src');"
            "from scripts.render_semantics import render;"
            "import json;print(len(render(json.load(sys.stdin))));assert 'torch' not in sys.modules"]
    run = subprocess.run(args, cwd=Path(__file__).resolve().parents[2],
                         input=json.dumps({"example": _example()}),
                         capture_output=True, encoding="utf-8", check=True)
    assert int(run.stdout) > 0


def test_javascript_helpers_and_syntax():
    node = shutil.which("node")
    if not node or int(subprocess.check_output(
            [node, "-p", "process.versions.node.split('.')[0]"])) < 18:
        pytest.skip("optional JavaScript checks require Node 18+")
    script = render({"example": _example()}).split("<script>")[1].split("</script>")[0]
    subprocess.run([node, "--check"], input=script, encoding="utf-8", check=True)
    tests = """
const assert=require("node:assert/strict");
assert.equal(fmt(null),"—");
assert.equal(delay(0.250),"250 毫秒");
assert.equal(delay(120),"120 秒");
assert.equal(nameOf("constructor"), "constructor");
assert.equal(tagLine({representation:"snapshot",unit:"h"}),"单次读数 · h");
assert.equal(tagLine({representation:"raw",sampling_hz:32,unit:"kPa"}),"原始采样 · 32 Hz · kPa");
"""
    subprocess.run([node], input=script.split("const cases=JSON.parse")[0] + tests,
                   encoding="utf-8", check=True)
