"""Contracts for the self-contained offline mechanism graph inspector."""
import json
from copy import deepcopy
import re
import shutil
import subprocess

import pytest

from phm_design.mechanism.graph import build, policy, seal
from phm_design.mechanism.view import render


def _case(title="试验台", connected=True):
    card = dict(
        schema="phm.autogen.mechanism.v1", id="rig", title=title, context="合成数据", split="按时间",
        entities=[dict(id="plant", kind="bench", label="台架")],
        channels=[dict(id=k, label=k, unit="W", hz=1, role="sensor", use="input") for k in ("a", "b")] +
                 [dict(id="total", label=title, unit="W", hz=1, role="derived", use="exclude")],
        evidence=[dict(id="ref", kind="document", scope="REFERENCE", source=title, note="数据字典"),
                  dict(id="joint", kind="policy", scope="PROPOSED", source="遮挡说明", note="一起遮挡")],
        relations=[
            dict(id="owns", kind="measures", inputs=["plant"], outputs=["a"],
                 evidence=["ref"], condition="常态", note="归属"),
            dict(id="power", kind="derives", inputs=["b", "a"], outputs=["total"],
                 evidence=["ref"], condition="常态", note=title, formula={"op": "sum"}),
            dict(id="mask", kind="mask", inputs=["a"], outputs=["b"],
                 evidence=["joint"], condition="同刻", note="策略"),
        ] if connected else [], exclude_fields=["batch"])
    graph = build(card)
    return dict(graph=graph, policy=policy(graph))


def _seed(html):
    return json.loads(re.search(r'<script type="application/json" id="seed">(.*?)</script>', html)[1])


def _report(**updates):
    result = dict(edge="power", rows=25, unit="W", status="review", mae=0.5, opposite_sign_mae=15.0)
    return dict(scope="TRAIN_ONLY", results=[{**result, **updates}])


def test_inert_text_no_external_resources_and_no_unrequested_data():
    hostile = '</script><img src="x" onerror="alert(1)">&\u2028<script>alert(1)</script>'
    row = _case(hostile)
    before = deepcopy(row)
    html = render([{**row, "samples": ["DO_NOT_EMBED"]}])
    assert row == before and html == render([row])
    assert _seed(html) == [row]
    assert html.count("</script>") == 2 and "<img" not in html and hostile not in html
    assert "DO_NOT_EMBED" not in html and "innerHTML" not in html and "eval(" not in html
    assert "default-src 'none'" in html and "connect-src 'none'" in html


def test_hyperedges_and_policies_preserved_across_cases_and_isolated_nodes():
    cases = [_case(), _case("未连接", connected=False)]
    html = render(cases)
    a, b = _seed(html)
    _, total, mask = a["graph"]["edges"]
    assert total["directed"] and total["inputs"] == ["b", "a"]
    assert not mask["directed"] and a["policy"]["mask_groups"] == [["a", "b"]]
    assert not b["graph"]["edges"] and len(b["policy"]["targets"]) == 3
    for control in ("dataset", "graph", "focus", "relation", "detail", "scope", "policy", "review", "groups"):
        assert f'id="{control}"' in html


def test_optional_residuals_are_per_case_and_include_only_display_fields():
    report = _report()
    cases = [{**_case(), "checks": _report(values=["DO_NOT_EMBED"])},
             {**_case(), "checks": _report(status="unavailable", rows=0, mae=None, opposite_sign_mae=None)},
             _case()]
    html = render(cases)
    a, b, c = _seed(html)
    assert a["checks"] == report and "DO_NOT_EMBED" not in html
    assert b["checks"]["results"][0]["mae"] is None and "checks" not in c


@pytest.mark.parametrize("report", [
    {**_report(), "scope": "RETROSPECTIVE"}, {**_report(), "graph_sha256": "0"*64},
    _report(status="approved"), _report(edge="mask"), _report(unit="V"),
    _report(mae=float("nan")), _report(opposite_sign_mae=-1), _report(rows=0),
    _report(status="unavailable"), {**_report(), "artifact_sha256": "f"*64},
    {**_report(), "results": _report()["results"] * 2},
])
def test_reject_mismatched_or_misleading_residuals(report):
    with pytest.raises(ValueError, match="MECHANISM_VIEW_INVALID_INPUT"):
        render([{**_case(), "checks": report}])


def test_reject_dangling_references_and_inconsistent_policies():
    row = _case()
    row["graph"]["edges"][0]["evidence"] = ["missing"]
    graph = seal({k: v for k, v in row["graph"].items() if k != "artifact_sha256"})
    inconsistent = _case()
    inconsistent["policy"]["targets"][0]["allowed"].append("a")
    inconsistent["policy"] = seal({k: v for k, v in inconsistent["policy"].items() if k != "artifact_sha256"})
    for invalid in ([], [{}], [row], [dict(graph=graph, policy=policy(graph))],
                    [inconsistent], [dict(graph=_case()["graph"], policy=_case("other")["policy"])]):
        with pytest.raises(ValueError, match="MECHANISM_VIEW_INVALID_INPUT"):
            render(invalid)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node unavailable")
def test_embedded_javascript_parses():
    source = render([_case()]).split("<script>")[1].split("</script>")[0]
    subprocess.run([shutil.which("node"), "--check"], input=source, encoding="utf-8", check=True, timeout=10)
