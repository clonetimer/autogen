"""Offline rendering tests, with no dependency on the optional model providers."""
import json

import pytest

from scripts import render_industrial_replay as report


@pytest.fixture
def replay():
    common = dict(start_utc="2026-01-01T00:00:00Z", decision_utc="2026-01-01T00:00:07Z",
                  model_prediction={"predicted_label": "HOT"},
                  health={"health_index": .15, "channel_z": {"oil": 7.1}},
                  localization={"status": "SUPPORTED",
                                "candidates": [{"component": "cooler", "fault_id": "HOT"}]})
    return {
        "schema": "phm.autogen.industrial-replay.v1",
        "fit": {"equipment_id": "pump", "origin": "synthetic", "sampling_hz": 1,
                "localization_backend": "builtin",
                "policy": {"window_samples": 8, "warning_z": 3, "alarm_z": 5,
                           "clear_z": 2, "raise_windows": 2, "clear_windows": 2}},
        "run": {"physical_id": "p1", "environment_id": "rated", "equipment_id": "pump",
                "session_id": "run", "source_sha256": "a"*64},
        "windows": [
            dict(common, state="ALARM", event="OPEN", evidence_agreement="AGREE"),
            dict(common, state="NORMAL", event="CLOSE", localization=None,
                 health={"health_index": .98, "channel_z": {"oil": .4}},
                 evidence_agreement="REVIEW_DISAGREEMENT"),
        ], "window_count": 2, "disagreement_windows": [2],
    }


def test_standalone_report_and_no_overwrite(replay, tmp_path):
    source, dest = tmp_path/"input.json", tmp_path/"report.html"
    source.write_text(json.dumps(replay), encoding="utf-8")
    args = ["--input", source.as_posix(), "--output", dest.as_posix()]
    report.main(args)
    page = dest.read_text(encoding="utf-8")
    assert all(s in page for s in ("<svg", "合成数据", "cooler · HOT", "oil +7.10",
                                   "请复核第 2 窗", "触发告警", "解除告警", "不用于设备控制"))
    assert all(s not in page for s in ("<script", "https:", "http:", " src="))
    with pytest.raises(SystemExit):
        report.main(args)
    assert dest.read_text(encoding="utf-8") == page


def test_escape_across_fields(replay):
    raw = '<script>alert("x")</script>'
    replay["run"]["physical_id"] = raw
    row = replay["windows"][0]
    row["model_prediction"]["predicted_label"] = raw
    row["localization"]["candidates"][0]["component"] = raw
    row["health"]["channel_z"] = {raw: -7}
    page = report.render(replay)
    assert raw not in page and page.count("&lt;script&gt;") >= 4


def test_unknown_gap_and_legacy_missing_agreement(replay):
    replay["windows"].insert(1, dict(replay["windows"][0], state="UNKNOWN", event=None,
                                      health=None, localization=None, model_prediction=None))
    replay["window_count"] = 3
    for row in replay["windows"]:
        del row["evidence_agreement"]
    del replay["disagreement_windows"]
    page = report.render(replay)
    assert "未知" in page and "缺少健康参考" in page and "未记录" in page
    assert 'stroke-width="2.5"' not in page


def test_explicit_limits_preserve_total_and_late_conflict(replay, monkeypatch):
    monkeypatch.setattr(report, "LIMIT", 1)
    page = report.render(replay)
    assert "仅显示前 1 窗" in page and "请复核第 2 窗" in page
    assert page.count("<tr>") == 2


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), 1.1, "<script>"])
def test_reject_invalid_svg_values(replay, bad):
    replay["windows"][0]["health"]["health_index"] = bad
    with pytest.raises(ValueError):
        report.render(replay)


@pytest.mark.parametrize(("method", "unit", "expected"), [
    ("knn", "physical_id", ("第 3 近邻距离", "按设备")),
    ("peak_z", "session_id", ("最大绝对偏离", "按采集会话")),
])
def test_calibrated_report_uses_rank_policy(replay, method, unit, expected):
    replay["fit"]["calibration"] = dict(method=method, unit=unit, alpha=.1)
    for row, p in zip(replay["windows"], (1 / 21, 1.)):
        row["calibrated"] = dict(status="READY", n=20, score=1/p, p_value=p, threshold=6.25)
    page = report.render(replay)
    assert all(s in page for s in (*expected, "20 个健康校准组", "严格高于 6.25", "秩 p 值",
                                   "0.047619", "p ≤ 0.2", "p ≤ 0.1", "p &gt; 0.3",
                                   "校准后的单窗关注条件"))
    assert "窗达到 5" not in page and "最大绝对偏离达到 3" not in page
    replay["windows"][0]["calibrated"]["p_value"] = float("nan")
    with pytest.raises(ValueError, match="calibration"):
        report.render(replay)


def test_unavailable_calibration_never_implies_fixed_alarm_policy(replay):
    for row in replay["windows"]:
        row.update(state="UNKNOWN", event=None, evidence_agreement="INSUFFICIENT",
                   calibrated=dict(status="ABSTAIN", n=4, p_value=None, score=None))
    with pytest.raises(ValueError, match="receipt"):
        report.render(replay)
    replay["fit"]["calibration"] = dict(method="knn", unit="physical_id", alpha=.1)
    page = report.render(replay)
    assert "4 个可用校准组" in page and "不回退到固定阈值" in page
    assert "窗达到 5" not in page and "p ≤ 0.1" not in page


def test_posthoc_event_section_checks_run_identity_and_early_alarm(replay, tmp_path):
    replay["fit"]["design_sha256"] = "1" * 64
    replay["windows"][1].update(start_utc="2026-01-01T00:00:08Z",
                                decision_utc="2026-01-01T00:00:15Z")
    replay["events"] = [
        dict(window=i, decision_utc=w["decision_utc"], event=w["event"])
        for i, w in enumerate(replay["windows"], 1)
    ]
    replay["last_state"] = "NORMAL"
    truth = {
        "schema": "phm.autogen.event-truth.v1", "physical_id": "p1", "session_id": "run",
        "source_sha256": "a" * 64,
        "window_samples": 8, "sampling_hz": 1, "window_count": 2,
        "events": [dict(event_id="f1", first_window=2, last_window=2)],
    }
    source, labels, dest = (tmp_path / f for f in ("replay.json", "truth.json", "report.html"))
    source.write_text(json.dumps(replay), encoding="utf-8")
    args = ["--input", str(source), "--event-truth", str(labels), "--output", str(dest)]
    labels.write_text(json.dumps(dict(truth, physical_id="other")), encoding="utf-8")
    with pytest.raises(SystemExit):
        report.main(args)
    assert not dest.exists()
    labels.write_text(json.dumps(truth), encoding="utf-8")
    report.main(args)
    page = dest.read_text(encoding="utf-8")
    assert "漏检 1 个" in page and "误报 1 次" in page and "窗口为 1" in page
    truth["events"][0].update(first_window=1)
    page = report.render(replay, truth=truth)
    assert "命中 1 个" in page and "误报 0 次" in page and "<td>7</td>" in page
    assert "告警覆盖窗" in page and "<td>1/2</td>" in page
    replay["windows"][1].update(state="ALARM", event=None)
    replay["events"].pop()
    replay["last_state"] = "ALARM"
    truth["events"][0].update(first_window=2)
    page = report.render(replay, truth=truth)
    assert "漏检 1 个" in page and "<td>是</td><td>1/1</td>" in page


def test_replay_size_budget_is_independent_of_manifest_budget(tmp_path):
    from phm_design.industrial_contracts.json_io import read_json, read_replay_json

    path = tmp_path / "report.json"
    payload = {"schema": "phm.autogen.industrial-replay.v1"}
    path.write_bytes(b" " * (16 * 1024 * 1024) + json.dumps(payload).encode())
    with pytest.raises(ValueError, match="OVERSIZED_MANIFEST"):
        read_json(path)
    assert read_replay_json(path) == payload
    path.write_bytes(b'{"schema":"a","schema":"b"}')
    with pytest.raises(ValueError, match="DUPLICATE_JSON_PROPERTY"):
        read_replay_json(path)
    path.write_bytes(b'{"schema":"other"}')
    with pytest.raises(ValueError, match="INVALID_EVENT_REPLAY"):
        read_replay_json(path)
