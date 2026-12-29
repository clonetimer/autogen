"""Offline, escaped rendering of paired model and health evaluations."""
from copy import deepcopy
import json

import pytest

from phm_design.industrial.evaluation import _metrics
from scripts import render_industrial_update as render_update


def _validation(seen):
    metrics = _metrics([(True, True if seen else None), (False, False if seen else None)])
    both = dict(model=metrics, single_window_health=metrics)
    return dict(aggregate=both, groups=[dict(physical_id="test_pump", environment_id="rated", **both)])


@pytest.fixture
def receipt():
    return dict(
        schema="phm.autogen.industrial-update.v1", version="a"*64, active="a"*64,
        parent=None, decision="ACTIVE", new_devices=["pump_1"],
        training=dict(records=42, devices=7, calibration_records=80),
        policy=dict(min_devices=1, min_recall=.8, max_false_alarm=.2, max_regression=0),
        diagnosis=[dict(context=None, status="FITTED", actual_fit_calls=43, selected_pipeline=dict(
            algorithm_family="linear", preprocessing="identity", input_channels=["pressure"]))],
        health_design=dict(
            status="RANKED", method="peak_z", reason=None,
            candidates=[dict(method="peak_z", worst_group_auc=.9, macro_auc=.95, actual_fit_calls=7)]),
        gate=dict(passed=True, reasons=[]), incumbent=None, candidate=_validation(True),
    )


def test_many_updates_and_overwrite(tmp_path, receipt):
    second = dict(receipt, version="b"*64, parent="a"*64, decision="PENDING",
                  incumbent=_validation(False))
    third = dict(second, version="c"*64, decision="REJECTED",
                 candidate=_validation(False), incumbent=_validation(True),
                 gate=dict(passed=False, reasons=["test_pump/rated/model/INCOMPLETE_COVERAGE"]))
    paths = []
    for i, data in enumerate((receipt, second, third)):
        path = tmp_path / f"r{i}.json"
        path.write_text(json.dumps(data), encoding="utf8")
        paths.append(str(path))
    dest = tmp_path / "review.html"
    args = ["--input", *paths, "--output", str(dest)]
    assert render_update.main(args) == 0
    page = dest.read_text(encoding="utf8")
    assert page.count("<article>") == 3
    assert all(x in page for x in (
        "已启用", "通过，待启用", "未通过", "已作答", "新增覆盖", "候选未覆盖全部记录", "单窗健康评估",
        "最差组 AUC", "90.0%", "95.0%", "100.0%（1/1）", "未覆盖（0/2）", "linear", "pressure"))
    assert page.index("a"*12) < page.index("b"*12) < page.index("c"*12)
    assert all(x not in page for x in ("<script", " src=", "http:", "https:"))
    with pytest.raises(SystemExit):
        render_update.main(args)
    assert dest.read_text(encoding="utf8") == page


def test_presets_and_deltas(receipt):
    receipt["diagnosis"][0].update(selected_pipeline=None, status="ABSTAIN", context=["P1", "rated"])
    receipt.update(incumbent=_validation(True), parent="c"*64)
    receipt["health_design"].update(status="PRESET", reason="INCOMPLETE_FOLD_COVERAGE", candidates=[])
    receipt["gate"]["aggregate"] = dict(model=dict(delta=dict(records=2, recall=0, false_alarm=0)))
    before = deepcopy(receipt)
    page = render_update.render([receipt])
    assert "预设最大标准化偏离，未排名" in page and "最差组 AUC" not in page
    assert "P1 / rated" in page and "ABSTAIN" in page and "2 条可比记录" in page
    assert receipt == before


def test_escape_all_report_values(receipt):
    raw = '<script>alert("X")</script>'
    receipt["new_devices"].append(raw)
    receipt["candidate"]["groups"][0]["physical_id"] = raw
    receipt["diagnosis"][0]["selected_pipeline"]["input_channels"].append(raw)
    receipt["gate"]["reasons"] = [raw]
    page = render_update.render([receipt])
    assert raw not in page and page.count("&lt;script&gt;") >= 4


@pytest.mark.parametrize("change", [
    lambda r: r.update(schema="unknown"),
    lambda r: r.update(version="<script>"),
    lambda r: r["training"].update(records=True),
    lambda r: r["policy"].update(min_recall=float("nan")),
    lambda r: r["gate"].update(passed=False),
    lambda r: r["candidate"]["groups"].clear(),
    lambda r: r["health_design"]["candidates"][0].update(macro_auc=2),
])
def test_invalid_receipt(change, receipt):
    change(receipt)
    with pytest.raises(ValueError):
        render_update.render([receipt])


def test_unpaired_receipts(receipt):
    receipt["incumbent"] = _validation(True)
    receipt["incumbent"]["groups"][0]["physical_id"] = "other"
    with pytest.raises(ValueError, match="Unpaired"):
        render_update.render([receipt])


def test_malformed_second_report_leaves_no_output(tmp_path, receipt):
    first, other, dest = (tmp_path / n for n in ("first.json", "second.json", "report.html"))
    first.write_text(json.dumps(receipt), encoding="utf8")
    other.write_text('{"schema":"first","schema":"second"}', encoding="utf8")
    with pytest.raises(SystemExit):
        render_update.main(["--input", str(first), str(other), "--output", str(dest)])
    assert not dest.exists()


def test_diagnosis_comparison_preserves_shortlist_order(receipt):
    spec = dict(algorithm_family="linear", preprocessing="identity", source_worst_group_recall=.8,
                source_worst_group_specificity=.6, source_macro_balanced_accuracy=.75)
    receipt["diagnosis"][0].update(
        selection_objective="MAXIMIN_RECALL_SPECIFICITY", shortlist=["first", "second"],
        candidates=[dict(spec, pipeline_id="second"), dict(spec, pipeline_id="first")])
    page = render_update.render([receipt])
    assert "2 条诊断流程的训练排名" in page and "60.0%" in page
    assert page.index(">first<") < page.index(">second<")
