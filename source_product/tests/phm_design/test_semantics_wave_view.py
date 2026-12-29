"""Offline unlabeled waveform review and JSON draft integrity."""
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from phm_design.io import digest
from phm_design.semantics.annotations import blank_annotations, check_annotations
from scripts.render_waveforms import main, render


def _seal(data):
    data["review_sha256"] = digest({k: v for k, v in data.items() if k != "review_sha256"})
    return data


@pytest.fixture
def review():
    channels = [dict(name="PT_01", unit="bar"), dict(name="vibration", unit="mm/s")]
    queue = []
    for i, selection in enumerate(("contrast", "coverage", "insufficient")):
        rid = f"load_{i}"
        points = [[0, 6], [2, 7], [0, 6], [2, 7]]
        features = [dict(channel=ch["name"], mean=1, rms=1.414, std=1, mean_abs_step=2,
                         peak_to_peak=2) for ch in channels]
        queue.append(dict(record_id=rid, physical_id=f"machine_{i}", session_id="batch_02",
                          environment_id="high", start_utc="2026-03-03T08:00:00.000001Z",
                          end_utc="2026-03-03T08:00:02.000001Z", source_sha256=digest(rid),
                          peer_count=5 if i < 2 else 1, selection=selection,
                          reason="组内相邻差有变化，需回查采集工况。", values=points, features=features,
                          reference=dict(record_id=f"peer_{i}", values=list(reversed(points)))
                          if i < 2 else None))
    return _seal(dict(schema="phm.autogen.wave-review.v1", input_sha256=digest("input"),
                      records=11, devices=3, environments=1, sampling_hz=2, window_samples=4,
                      origin="synthetic", arrival_scope="unknown", channels=channels,
                      issues=[dict(code="DELAY", severity="WARN", path="/",
                                   detail="缺少逐点到达时间。", action="请核对采集链路。")], queue=queue))


def test_offline_payload_and_inert_untrusted_content(review):
    attack = '</script><img src=x onerror="alert(0)"> & \u2028'
    review["queue"][0]["reason"] = attack
    review["issues"][0]["action"] = attack
    _seal(review)
    before = deepcopy(review)
    html = render(review)
    assert review == before
    assert html.count("</script>") == 2 and "<img" not in html
    assert not re.search(r"<(?:script|iframe|link|img)\b[^>]*(?:src|href)=", html, re.I)
    assert "connect-src 'none'" in html
    for word in (".innerHTML", "fetch(", "localStorage", "sessionStorage", "indexedDB", "eval("):
        assert word not in html
    assert json.loads(re.search(r'<script type="application/json" id="seed">(.*?)</script>',
                                html).group(1)) == review


@pytest.mark.parametrize("kind", ["digest", "duplicate", "sample", "identity", "channel",
                                  "substitution", "rate", "reference", "empty", "feature"])
def test_bound_queue_and_trace_integrity(review, kind):
    first = review["queue"][0]
    if kind == "digest":
        first["values"][0][0] = 777
    elif kind == "duplicate":
        review["queue"][1]["record_id"] = first["record_id"]
    elif kind == "sample":
        first["values"][0].pop()
    elif kind == "identity":
        first["source_sha256"] = "bad"
    elif kind == "channel":
        review["channels"].reverse()
    elif kind == "substitution":
        first["reference"]["record_id"] = first["record_id"]
    elif kind == "rate":
        review["sampling_hz"] = 0
    elif kind == "reference":
        first["reference"]["values"].pop()
    elif kind == "empty":
        review["queue"].clear()
    elif kind == "feature":
        first["features"][0]["std"] = True
    if kind != "digest":
        _seal(review)
    with pytest.raises(ValueError, match="WAVE_VIEW"):
        render(review)


def test_cli_lightweight_does_not_overwrite(review, tmp_path):
    src = tmp_path / "review.json"
    dst = tmp_path / "nested" / "report.html"
    src.write_text(json.dumps(review), encoding="utf-8")
    args = ["--review", str(src), "--output", str(dst)]
    script = Path(__file__).resolve().parents[2] / "scripts/render_waveforms.py"
    subprocess.run([sys.executable, "-I", "-S", str(script), *args], cwd=tmp_path, check=True)
    assert dst.read_text(encoding="utf-8") == render(review)
    with pytest.raises(SystemExit):
        main(args)


def test_browser_model_matches_python_and_rejects_missing_evidence(review):
    node = shutil.which("node")
    if not node or int(subprocess.check_output(
            [node, "-p", "process.versions.node.split('.')[0]"])) < 18:
        pytest.skip("optional JavaScript checks require Node 18+")
    js = render(review).split("<script>")[1].split("</script>")[0]
    subprocess.run([node, "--check"], input=js, encoding="utf-8", check=True)
    checks = """
const assert=require('node:assert/strict');
const draft=emptyDraft(r);
const a=draft.records[0],b=draft.records[1], end=r.queue[0].end_utc;
const bad=i=>violation(draft.records,i,end);
assert.equal(bad(0),'');
assert.deepEqual(draft,initial);
assert.equal(features(r.queue[0].values,0).mean_abs_step,2);
assert.equal(features(r.queue[0].values,0).std,1);
a.status='CONFIRMED';
assert(bad(0));
Object.assign(a,{finding:'工况切换',reference:'WO-01',reviewer:'R01',confirmed_utc:'2026-03-03T08:00:03Z'});
assert.equal(bad(0),'');
for(const field of fields.slice(1)){
 const value=a[field];
 a[field]='   ';assert(bad(0));a[field]=value;
}
b.status='RECHECK';
for(const stamp of ['2026-02-30T08:00:03Z','2026-03-03T08:00:02Z','2026-03-03T08:00:03']){
 b.confirmed_utc=stamp;assert(bad(1));
}
Object.assign(b,{finding:'需复测',reference:' WO-01 ',reviewer:'R02',confirmed_utc:'2026-03-03T08:00:03Z'});
assert.equal(bad(1),'');
b.status='CONFIRMED';assert(bad(1));assert(bad(0));
b.reference='WO-02';assert.equal(bad(1),'');
console.log(JSON.stringify(draft));
"""
    preamble = "const r=" + json.dumps(review) + ",initial=" + json.dumps(blank_annotations(review))
    code = js.split("const $=")[0] + "\n" + preamble + ";\n" + checks
    output = subprocess.run([node], input=code, encoding="utf-8", capture_output=True, check=True)
    result = check_annotations(review, json.loads(output.stdout))
    assert result["counts"] == {"UNKNOWN": 1, "RECHECK": 0, "CONFIRMED": 2}
    assert not result["training_ready"]
