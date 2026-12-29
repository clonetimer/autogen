"""Synthetic offline discovery viewer contract and browser-boundary regressions."""

import json
import re
import shutil
import subprocess

import pytest

from phm_design.discovery.clock import load_series
from phm_design.discovery.structure import describe
from phm_design.discovery.view import render


@pytest.fixture
def payload(tmp_path):
    # One constant channel with undefined correlations, plus a real break in the clock.
    sources = [dict(file="signals.csv", group="thermal", channels=["left", "right"])]
    (tmp_path / "signals.csv").write_text(
        "".join(f"{i + 3 * (i >= 65)},{i % 3},8\n" for i in range(100)), encoding="utf-8"
    )
    t, x, seg, audit = load_series(tmp_path, sources, clock="elapsed_seconds")
    structure = describe(t, x, seg, sources, scope="FULL_DESCRIPTIVE")
    return dict(
        schema="phm.autogen.discovery-view.v1", title="波形", context="合成", unit="℃",
        clock_note="相对秒数", time_confirmed=True, channel_labels=dict(left="左", right="右"),
        group_labels=dict(thermal="温度"), elapsed=t.tolist(), values=x.tolist(),
        segments=seg.tolist(), audit=audit, structure=structure, train_end=60, validation_end=80,
        results=[dict(channel="left", kind="forecast", horizon=1, selected="ridge_grid",
                      reference="lag2", model_mae=1.2, baseline_mae=1.0, gain=-0.2,
                      validation_mae=0.5, records=16, reason="validation")],
        events=[dict(channel="right", selected="base_rate", records=16, baseline_brier=0,
                     model_brier=0, change_rate=0, gain=None)],
    )


@pytest.mark.parametrize("confirmed", [False, True])
def test_view_preserves_values_boundaries_and_untrusted_labels(payload, confirmed):
    payload["time_confirmed"] = confirmed
    payload["channel_labels"]["left"] = '</script><script>alert("unsafe")</script>&\u2028'
    html = render(payload)
    assert html.count("<script") == html.count("</script>") == 2
    assert "<script src" not in html and "innerHTML" not in html and "alert(" in html
    assert "connect-src 'none'" in html and "default-src 'none'" in html
    data = re.search('<script type="application/json" id="seed">(.*?)</script>', html)[1]
    assert "<" not in data and "&" not in data and json.loads(data) == payload
    assert payload["audit"]["breaks"][0]["left_row"] == 65
    assert payload["structure"]["level_correlation"][0][1] is None
    for name in ("channel", "overview", "plot", "difference", "taskFilter", "eventRows"):
        assert html.count(f'id="{name}"') == 1


@pytest.mark.parametrize("mutate", [
    lambda p: p["elapsed"].__setitem__(2, 0),
    lambda p: p["values"][0].pop(),
    lambda p: p["values"][0].__setitem__(0, float("inf")),
    lambda p: p["segments"].__setitem__(2, 2),
    lambda p: p["audit"]["channels"].reverse(),
    lambda p: p["audit"]["breaks"].clear(),
    lambda p: p["structure"]["level_correlation"].pop(),
    lambda p: p["structure"]["difference_correlation"][1].__setitem__(0, 1.01),
    lambda p: p["structure"].update(scope="TRAIN_ONLY"),
    lambda p: p.update(validation_end=60),
    lambda p: p.update(time_confirmed="false"),
    lambda p: p["results"][0].update(channel="absent"),
    lambda p: p["events"][0].update(model_brier=float("nan")),
])
def test_rejects_invalid_evidence(payload, mutate):
    mutate(payload)
    with pytest.raises(ValueError, match="DISCOVERY_VIEW_INVALID_INPUT"):
        render(payload)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is optional")
def test_embedded_js_syntax(payload):
    del payload["events"]
    html = render(payload)
    js = html.split("<script>")[1].split("</script>")[0]
    subprocess.run([shutil.which("node"), "--check"], input=js, encoding="utf-8", check=True, timeout=10)
