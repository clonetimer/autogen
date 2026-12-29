"""Shape, dependent fields and cross-value checks without a training backend."""
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from phm_design.design_input.catalog import SCHEMA, build_schema, validate_contract


def contract(layout="sequence", kind="classification", classes=2):
    channel = {"name": "strain", "modality": "custom_gauge", "unit": "1",
               "available_at_decision": True}
    task = {"kind": kind, "target": "condition", "definition": "按巡检结果判定",
            "label_source": "质检记录，运行后确认"}
    obj = {
        "schema": SCHEMA, "project_id": "project-04",
        "asset": {"type_id": "gantry.v2", "family": "new_device"},
        "input": {"layout": layout, "channels": [channel]},
        "task": task,
        "data": {"origin": "unknown", "license": "仅内部", "split": "physical_group",
                 "embargo_seconds": 0},
        "budget": {"max_trials": 2, "max_fit_seconds": 5.5, "max_memory_mb": 32, "seed": 0},
        "lifecycle": {"mode": "initial"},
        "extensions": {"plant.sensor.source": "自定义来源"},
    }
    if kind in ("classification", "anomaly_detection"):
        task["labels"] = ["ok", "worn", "loose"][:classes]
        if (layout == "sequence" and classes == 2) or kind == "anomaly_detection":
            task["healthy_label"] = "ok"
        metric = "health_deviation" if kind == "anomaly_detection" else "macro_f1"
    else:
        task["unit"] = "h"
        metric = "concordance" if kind == "remaining_life" else "mae"
        if kind == "forecasting":
            task["horizon_seconds"] = 3600
    if layout == "sequence":
        obj["input"].update(time_field="clock", window_samples=60)
        channel["sampling_hz"] = 2
        if kind in ("classification", "anomaly_detection") and classes == 2:
            if kind == "classification":
                metric = "worst_recall_specificity"
            obj["monitor"] = {"clear_z": 0, "warning_z": 2, "alarm_z": 3.5,
                              "raise_windows": 2, "clear_windows": 1}
            channel.update(statistic="rms", scale_floor=1e-8)
    obj["objective"] = {"metric": metric}
    return obj


def paths(obj):
    return {issue["path"] for issue in validate_contract(obj)}


def cases():
    for layout in ("sequence", "tabular"):
        for kind in ("classification", "anomaly_detection", "regression", "forecasting", "remaining_life"):
            yield contract(layout, kind)
        yield contract(layout, classes=3)
    generic = contract()
    generic.pop("monitor")
    generic["task"].pop("healthy_label")
    generic["input"]["channels"][0].pop("statistic")
    generic["input"]["channels"][0].pop("scale_floor")
    yield generic
    update = contract()
    update["data"].update(split="temporal_forward", embargo_seconds=1)
    update["lifecycle"] = {"mode": "update", "trigger": "approved_drift",
                           "parent_version": "a" * 64, "use_unlabeled": True}
    update["acceptance"] = {"min_devices": 1, "min_recall": 1, "max_false_alarm": 0,
                            "max_regression": 0.02, "alpha": 0.2}
    update["search"] = {"encoders": ["linear", "cnn1d"], "kernels": [1, 31],
                        "widths": [1, 128], "steps": 1000, "transfer_steps": 500,
                        "spectral_fusion": False}
    update["budget"].update(max_parameters=100000, seed=2**32 - 1)
    yield update


def test_valid_shapes_do_not_imply_training_support():
    for obj in cases():
        previous = deepcopy(obj)
        assert validate_contract(obj) == []
        assert obj == previous
    obj = contract()
    channel = obj["input"]["channels"][0]
    obj["input"]["channels"].append(dict(channel, name="second", sampling_hz=1))
    assert not validate_contract(obj)  # asynchronous channels are describable
    for kind in ("classification", "regression"):
        obj = contract("tabular", kind)
        obj["budget"]["max_parameters"] = 99
        assert not validate_contract(obj)


def test_offline_without_installed_packages():
    source = Path(__file__).resolve().parents[2] / "src"
    code = """import json, sys
sys.path.insert(0, sys.argv[1])
from phm_design.design_input.catalog import build_schema, validate_contract
assert build_schema()['type'] == 'object'
assert validate_contract(json.load(sys.stdin)) == []
"""
    subprocess.run([sys.executable, "-I", "-S", "-c", code, str(source)],
                   input=json.dumps(contract()).encode(), check=True)


def test_required_unknown_keys_and_bad_values_aggregate_in_one_pass():
    obj = contract(kind="anomaly_detection")
    del obj["input"]["channels"][0]["sampling_hz"]
    del obj["monitor"]
    obj["task"].pop("healthy_label")
    obj["task"]["definition"] = " \t "
    obj["asset"]["vendor/order~id"] = True
    obj["extensions"] = {"vendor": "x", "site.note": {"training": True}, "team.x": " "}
    obj["input"]["channels"][0]["available_at_decision"] = False
    issues = validate_contract(obj)
    assert {item["path"] for item in issues} == {
        "/input/channels/0/sampling_hz", "/monitor", "/task/healthy_label", "/task/definition",
        "/asset/vendor~1order~0id", "/extensions/vendor", "/extensions/site.note",
        "/extensions/team.x", "/input/channels/0/available_at_decision",
    }
    assert all(set(item) == {"code", "path", "hint"} and item["code"].isascii()
               and not item["hint"].isascii() for item in issues)


def test_sequence_binary_monitor_is_optional_but_its_fields_are_coupled():
    obj = contract()
    monitor = obj.pop("monitor")
    assert paths(obj) == {"/input/channels/0/statistic", "/input/channels/0/scale_floor"}
    assert all("monitor" in issue["hint"] for issue in validate_contract(obj))
    channel = obj["input"]["channels"][0]
    channel.pop("statistic")
    channel.pop("scale_floor")
    assert not validate_contract(obj)
    obj["task"].pop("healthy_label")
    assert not validate_contract(obj)
    obj["monitor"] = monitor
    assert paths(obj) == {"/task/healthy_label", "/input/channels/0/statistic",
                          "/input/channels/0/scale_floor"}
    obj = contract(classes=3)
    obj["monitor"] = monitor
    assert paths(obj) == {"/monitor"}


def test_schema_version_and_budget_bounds():
    obj = contract()
    obj["schema"] = "phm.autogen.design-input.v2"
    obj["project_id"] = "bad\n"
    obj["input"]["channels"][0]["sampling_hz"] = 1_000_001
    obj["task"]["labels"] = ["ok", "ok"]
    obj["budget"].update(seed=2**32, max_trials=1, max_memory_mb=True, max_parameters=100001)
    obj["search"] = {"encoders": ["gru", "linear"]}
    assert paths(obj) == {"/schema", "/project_id", "/task/labels/1", "/budget/seed",
                          "/budget/max_trials", "/budget/max_memory_mb", "/budget/max_parameters",
                          "/input/channels/0/sampling_hz"}


def test_reject_malformed_unicode_before_computing_utf8_fingerprint():
    obj = contract()
    obj["task"]["definition"] = "\ud800"
    obj["extensions"]["team.\udfff"] = "invalid"
    issues = validate_contract(obj)
    assert {i["code"] for i in issues} == {"unicode", "namespace"}
    json.dumps(issues, ensure_ascii=False).encode("utf-8")


@pytest.mark.parametrize("name", ["CONDITION", "future_label", "target", "DEVICE_ID", "physical_id",
                                  "clock", "event_observed", "start_utc", "RuL", "health_index"])
def test_forbid_target_metadata_and_clock_as_features(name):
    obj = contract()
    obj["input"]["channels"][0]["name"] = name
    assert "/input/channels/0/name" in paths(obj)


def test_semantic_checks_and_window_limit():
    obj = contract()
    inputs = obj["input"]
    first = inputs["channels"][0]
    inputs["channels"].append(dict(first, name="STRAIN"))
    inputs["time_field"] = "condition"
    obj["task"]["healthy_label"] = "absent"
    obj["monitor"].update(clear_z=3, warning_z=3, alarm_z=2)
    assert paths(obj) == {"/input/channels/1/name", "/input/time_field",
                          "/task/healthy_label", "/monitor/warning_z", "/monitor/alarm_z"}
    inputs["window_samples"] = 100000
    inputs["channels"] = [dict(first, name=f"x{i}") for i in range(20)]
    assert "/input/window_samples" not in paths(obj)
    inputs["channels"].append(dict(first, name="extra"))
    assert "/input/window_samples" in paths(obj)


def test_layout_and_task_conditions():
    obj = contract("tabular")
    obj["input"].update(time_field="clock", window_samples=20)
    obj["input"]["channels"][0].update(sampling_hz=1, statistic="median", scale_floor=1)
    obj.update(monitor=contract()["monitor"], search={})
    obj["objective"]["metric"] = "worst_recall_specificity"
    assert paths(obj) == {"/monitor", "/search", "/input/time_field", "/input/window_samples",
                          "/input/channels/0/sampling_hz", "/input/channels/0/statistic",
                          "/input/channels/0/scale_floor", "/objective/metric"}
    obj = contract(kind="anomaly_detection")
    obj["task"]["labels"].append("loose")
    obj["budget"]["max_parameters"] = 50
    obj["search"] = {"steps": 2}
    assert paths(obj) == {"/search", "/budget/max_parameters", "/task/labels"}
    obj = contract("tabular", "forecasting")
    obj["task"].pop("horizon_seconds")
    obj["task"].pop("unit")
    obj["task"]["labels"] = ["a", "b"]
    assert paths(obj) == {"/task/horizon_seconds", "/task/unit", "/task/labels"}


def test_lifecycle_and_invalid_search():
    obj = contract()
    obj["lifecycle"]["mode"] = "update"
    assert paths(obj) == {"/lifecycle/parent_version", "/lifecycle/trigger", "/lifecycle/use_unlabeled"}
    obj = list(cases())[-1]
    obj["lifecycle"]["parent_version"] = "A" * 64
    obj["search"].update(encoders=["gru", "gru"], widths=[], kernels=[2], transfer_steps=501)
    obj["acceptance"].update(alpha=0.3, min_recall=-0.1)
    obj["data"]["embargo_seconds"] = 0
    assert paths(obj) == {"/lifecycle/parent_version", "/search/encoders/1", "/search/widths",
                          "/search/kernels/0", "/search/transfer_steps", "/acceptance/alpha",
                          "/acceptance/min_recall", "/data/embargo_seconds"}
    obj["lifecycle"]["mode"] = "initial"
    assert "/lifecycle/trigger" in paths(obj)


@pytest.mark.parametrize("bad", [None, [], {}, True, 0, math.nan, math.inf, "invalid"])
def test_reject_bad_types_and_nonfinite_numbers_without_crashing(bad):
    assert validate_contract(bad)
    obj = contract()
    obj["budget"].update(max_fit_seconds=bad, max_trials=bad)
    obj["task"]["labels"] = [bad, bad]
    obj["input"]["channels"] = [bad]
    obj["search"] = {"kernels": [bad]}
    assert {"/budget/max_trials", "/budget/max_fit_seconds", "/search/kernels/0"} <= paths(obj)
    obj.update(input=bad, monitor=bad, lifecycle=bad, task=bad, search=bad)
    assert validate_contract(obj)


def test_schema_is_independent_and_describes_fields():
    def check(rule):
        if "type" in rule:
            assert not rule["description"].isascii()
        for field in rule.get("properties", {}).values():
            check(field)
        if "items" in rule:
            check(rule["items"])

    schema = build_schema()
    check(schema)
    schema["required"].clear()
    assert build_schema()["required"]
    assert validate_contract({})


def test_draft_202012_and_runtime_share_dependent_field_rules():
    validator = pytest.importorskip("jsonschema").Draft202012Validator
    schema = json.loads(json.dumps(build_schema()))
    validator.check_schema(schema)
    check = validator(schema)
    for obj in cases():
        check.validate(obj)
        for key in ("task", "input", "data", "budget", "lifecycle", "objective", "monitor"):
            for field in obj.get(key, {}):
                changed = deepcopy(obj)
                del changed[key][field]
                assert check.is_valid(changed) == (not validate_contract(changed)), (key, field)
        if "monitor" in obj:
            changed = deepcopy(obj)
            del changed["monitor"]
            assert not check.is_valid(changed) and validate_contract(changed)
        obj["objective"]["metric"] = "mae" if obj["objective"]["metric"] != "mae" else "macro_f1"
        assert not check.is_valid(obj)
        assert paths(obj) == {"/objective/metric"}
