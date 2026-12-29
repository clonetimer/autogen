"""The field survey can document gaps without declaring that fitting is possible."""
from copy import deepcopy

import pytest

from phm_design.composition import default_components
from phm_design.semantics.protocol import assess, assess_unlabeled, schemas, validate_document


def _cards(sequence=True):
    channels = [dict(name="drive", modality="current", unit="A", available_at_decision=True)]
    spec = dict(layout="tabular", channels=channels)
    if sequence:
        channels[0]["sampling_hz"] = 10
        spec.update(layout="sequence", time_field="utc", window_samples=20)
    return dict(
        data=dict(schema="phm.autogen.data.v1", project_id="survey", input=spec,
                  asset=dict(type_id="Drive", family="motor"),
                  data=dict(origin="synthetic", license="test", split="physical_group",
                            embargo_seconds=0)),
        task=dict(schema="phm.autogen.task.v1",
                  task=dict(kind="classification", target="state", definition="电机状态",
                            labels=["OK", "WEAR"], label_source="拆检确认"),
                  objective=dict(metric="macro_f1")),
        components=default_components(),
        strategy=dict(schema="phm.autogen.strategy.v1", mode="initial", optimizer="adam",
                      learning_rate=0.01, steps=5, seed=0, max_candidates=4, max_depth=2,
                      max_parameters=4096, max_nodes=24, max_memory_mb=128, max_macs=10**6,
                      max_fit_seconds=10, allow_parallel=True),
    )


def _case(sequence=True):
    binding = dict(channel="drive", source="meter", field="驱动.实际电流", unit="A",
                   max_delay_s=0.3 if sequence else 0.2, representation="raw" if sequence else "snapshot")
    if sequence:
        binding["sampling_hz"] = 10
    observations = dict(schema="phm.autogen.observations.v1", as_of_utc="2026-04-01T00:00:00Z",
                        adapter="historian" if sequence else "v7", bindings=[binding],
                        sources=[
                            dict(id="meter", kind="plc", form="long_csv" if sequence else "table_csv",
                                 availability="delayed", permission="approved", description="变频器采集"),
                            dict(id="orders", kind="work_order", form="event_csv", availability="offline",
                                 permission="approved", description="维修复核"),
                            dict(id="thermo", kind="inspection", form="image", availability="offline",
                                 permission="unknown", description="未使用的热成像存档")],
                        label=dict(source="orders", field="target", verification="confirmed"))
    needs = dict(schema="phm.autogen.needs.v1", target="state", decision="运行结束后判断状态",
                 action="列入维修复核清单", decision_delay_s=0.2, horizon_s=0,
                 requirements=[dict(id="main", channels=["drive"], priority="required",
                                    information="local_order" if sequence else "tabular_value",
                                    min_samples=20 if sequence else 1, min_hz=10 if sequence else 0,
                                    rationale="由相邻电流变化或人工点检获得状态线索")])
    return _cards(sequence), observations, needs


def _set(doc, path, value):
    for key in path[:-1]:
        doc = doc[key]
    doc[path[-1]] = value


def _issues(case):
    issues = assess(*case)
    assert all(set(i) == {"code", "path", "detail", "action", "severity"} and all(i.values())
               and i["path"].startswith("/") for i in issues)
    return {i["code"]: i["severity"] for i in issues}


def test_draft_schemas_are_independent_and_strict():
    validator = pytest.importorskip("jsonschema").Draft202012Validator
    for key, doc in zip(("observations", "needs"), _case()[1:], strict=True):
        schema = schemas()[key]
        validator.check_schema(schema)
        validation = validator(schema)
        validation.validate(doc)
        for field in [*doc, "typo"]:
            invalid = dict(doc)
            if field in doc:
                del invalid[field]
            else:
                invalid[field] = True
            assert not validation.is_valid(invalid)
            with pytest.raises(ValueError):
                validate_document(key, invalid)
        schema["properties"].clear()
        assert schemas()[key]["properties"]
    with pytest.raises(ValueError, match="SEMANTIC_DOCUMENT"):
        validate_document("x", {})


@pytest.mark.parametrize("path,value", [
    ((1, "as_of_utc"), "2026-02-29T00:00:00Z"),
    ((1, "as_of_utc"), "2026-03-01T08:00:00+08:00"),
    ((1, "label", "verification"), "suspect"),
    ((1, "sources", 0, "description"), "   "),
    ((1, "sources", 0, "id"), "ORDERS"),
    ((1, "sources", 0, "permission"), True),
    ((1, "bindings", 0, "sampling_hz"), float("inf")),
    ((1, "bindings", 0, "max_delay_s"), -1),
    ((1, "bindings", 0, "max_delay_s"), False),
    ((1, "bindings", 0, "unit"), ""),
    ((2, "horizon_s"), -1),
    ((2, "decision_delay_s"), float("nan")),
    ((2, "requirements", 0, "channels"), ["drive", "drive"]),
    ((2, "requirements", 0, "information"), "conv"),
    ((2, "requirements", 0, "min_samples"), 1.5),
    ((2, "requirements", 0, "priority"), "unknown"),
])
def test_invalid_structure_rejected_before_binding(path, value):
    case = _case()
    _set(case, path, value)
    with pytest.raises(ValueError):
        assess(*case)


@pytest.mark.parametrize("sequence", [False, True])
def test_deadline_boundary_approved_delayed_input_offline_truth_and_unused_unverified_source(sequence):
    case = _case(sequence)
    original = deepcopy(case)
    assert not assess(*case)
    assert case == original
    case[1]["bindings"][0]["max_delay_s"] += 0.000001
    assert _issues(case) == {"LATE_INPUT": "BLOCK"}


def test_wave_export_has_separate_annotation_evidence():
    case = _case()
    case[1]["adapter"] = "v7"
    case[1]["sources"][0].update(kind="waveform", form="wave_csv")
    assert not assess(*case)
    del case[1]["bindings"][0]["sampling_hz"]
    assert _issues(case)["RATE_MISMATCH"] == "BLOCK"


@pytest.mark.parametrize("path,value,code", [
    ((0, "data", "data", "origin"), "unknown", "UNVERIFIED_ORIGIN"),
    ((1, "sources", 0, "kind"), "work_order", "LABEL_ALIAS"),
    ((1, "sources", 0, "form"), "text", "SOURCE_FORM"),
    ((1, "sources", 0, "availability"), "offline", "AVAILABILITY"),
    ((1, "sources", 0, "availability"), "unknown", "AVAILABILITY"),
    ((1, "sources", 0, "permission"), "denied", "PERMISSION"),
    ((1, "sources", 1, "permission"), "unknown", "PERMISSION"),
    ((1, "sources", 1, "kind"), "alarm", "LABEL_SOURCE"),
    ((1, "sources", 1, "form"), "image", "LABEL_SOURCE"),
    ((1, "bindings", 0, "unit"), "mA", "UNIT_MISMATCH"),
    ((1, "bindings", 0, "channel"), "unknown", "UNKNOWN_CHANNEL"),
    ((1, "bindings", 0, "field"), " STATE ", "LABEL_ALIAS"),
    ((1, "bindings", 0, "field"), "Ｔａｒｇｅｔ", "LABEL_ALIAS"),
    ((1, "bindings", 0, "field"), "physical_id", "LABEL_ALIAS"),
    ((1, "bindings", 0, "source"), "orders", "LABEL_ALIAS"),
    ((1, "bindings", 0, "source"), "not_registered", "UNKNOWN_SOURCE"),
    ((1, "bindings", 0, "representation"), "unknown", "UNKNOWN_REPRESENTATION"),
    ((1, "bindings", 0, "sampling_hz"), 20, "RATE_MISMATCH"),
    ((1, "label", "source"), "unknown", "UNKNOWN_SOURCE"),
    ((1, "label", "field"), "alarm", "LABEL_FIELD"),
    ((1, "label", "verification"), "weak", "LABEL_VERIFICATION"),
    ((1, "bindings"), [], "MISSING_BINDING"),
    ((2, "horizon_s"), 1, "UNSUPPORTED_HORIZON"),
    ((2, "target"), "other", "TARGET_MISMATCH"),
    ((2, "requirements", 0, "channels"), ["oil"], "MISSING_CHANNEL"),
    ((2, "requirements", 0, "min_hz"), 10.01, "MIN_HZ"),
    ((2, "requirements", 0, "min_samples"), 21, "MIN_SAMPLES"),
    ((2, "requirements", 0, "information"), "tabular_value", "NO_CAPABILITY_INPUT"),
    ((2, "requirements", 0, "information"), "channel_interaction", "NO_CAPABILITY_INPUT"),
])
def test_incompatible_declarations_report_actionable_block(path, value, code):
    case = _case()
    _set(case, path, value)
    assert _issues(case)[code] == "BLOCK"


def test_duplicate_bindings_and_raw_field_aliases_rejected():
    case = _case()
    bindings = case[1]["bindings"]
    bindings.append(dict(bindings[0], field="驱动.实际电流 "))
    assert _issues(case) == {"DUPLICATE_FIELD": "BLOCK", "DUPLICATE_BINDING": "BLOCK"}


@pytest.mark.parametrize("info", ["local_order", "dispersion", "extrema", "net_change", "global_context"])
def test_aggregated_values_do_not_restore_raw_temporal_information(info):
    case = _case()
    requirement = case[2]["requirements"][0]
    requirement["information"] = info
    case[1]["bindings"][0]["representation"] = "rms"
    assert _issues(case) == {"NO_CAPABILITY_INPUT": "BLOCK"}
    requirement["priority"] = "preferred"
    assert _issues(case) == {"NO_CAPABILITY_INPUT": "WARN"}
    case[1]["bindings"][0]["representation"] = "state"
    assert not assess(*case)


def test_preferred_cannot_relax_model_input_and_governance_checks():
    case = _case(False)
    case[2]["requirements"][0].update(priority="preferred", min_hz=10, min_samples=2)
    case[1]["sources"][0]["permission"] = "denied"
    assert _issues(case) == {"PERMISSION": "BLOCK", "MIN_HZ": "WARN", "MIN_SAMPLES": "WARN"}


def _unlabeled():
    cards, obs, _ = _case()
    obs["label"] = None
    obs["sources"] = obs["sources"][:1]
    obs["bindings"][0]["max_delay_s"] = None
    return cards["data"], obs


def test_null_fields_require_explicit_evidence_mode():
    validator = pytest.importorskip("jsonschema").Draft202012Validator(schemas()["observations"])
    data, obs = _unlabeled()
    validator.validate(obs)
    validate_document("observations", obs)
    warning, = assess_unlabeled(data, obs)
    assert warning["severity"] == "WARN" and warning["code"] == "AVAILABILITY"
    assert warning["path"] == "/observations/bindings/0/source"
    cards, _, needs = _case()
    assert _issues((cards, obs, needs)) == {"LABEL_REQUIRED": "BLOCK", "DELAY_REQUIRED": "BLOCK"}
    # Unavailability of ground truth is evidence. Missing or malformed fields
    # cannot silently switch protocols or create a fictitious zero delay.
    for key in ("label", "max_delay_s"):
        for value in (False, {}, [], "", "null", -1, None):
            broken = deepcopy(obs)
            target = broken if key == "label" else broken["bindings"][0]
            if value is None:
                del target[key]
            else:
                target[key] = value
            assert not validator.is_valid(broken)
            with pytest.raises(ValueError, match=key):
                validate_document("observations", broken)


def test_modes_guard_against_unintended_label_access_or_unknown_delivery_bounds():
    cards, obs, needs = _case()
    assert {i["code"] for i in assess_unlabeled(cards["data"], obs) if i["severity"] == "BLOCK"} == {
        "LABEL_NOT_NULL"}
    obs["bindings"][0]["max_delay_s"] = None
    assert _issues((cards, obs, needs)) == {"DELAY_REQUIRED": "BLOCK"}
    obs["bindings"][0]["max_delay_s"] = 0
    obs["label"] = None
    assert _issues((cards, obs, needs)) == {"LABEL_REQUIRED": "BLOCK"}


@pytest.mark.parametrize("adapter,form", [("historian", "long_csv"), ("v7", "wave_csv")])
@pytest.mark.parametrize("availability", ["offline", "delayed", "unknown", "online"])
def test_exploration_no_deadline_or_dummy_task(adapter, form, availability):
    data, obs = _unlabeled()
    obs["adapter"] = adapter
    obs["sources"][0].update(availability=availability, form=form)
    obs["bindings"][0].update(representation="state", max_delay_s=86400)
    original = deepcopy((data, obs))
    issues = assess_unlabeled(data, obs)
    expected = [] if availability == "online" else [("AVAILABILITY", "WARN")]
    assert [(i["code"], i["severity"]) for i in issues] == expected
    assert (data, obs) == original


@pytest.mark.parametrize("path,value,code", [
    ((0, "data", "origin"), "unknown", "UNVERIFIED_ORIGIN"),
    ((0, "data"), dict(origin="synthetic", license="test", split="temporal_forward", embargo_seconds=1),
     "UNSUPPORTED_SPLIT"),
    ((1, "sources", 0, "permission"), "unknown", "PERMISSION"),
    ((1, "sources", 0, "permission"), "denied", "PERMISSION"),
    ((1, "sources", 0, "kind"), "work_order", "LABEL_ALIAS"),
    ((1, "sources", 0, "kind"), "document", "LABEL_ALIAS"),
    ((1, "sources", 0, "form"), "wave_csv", "SOURCE_FORM"),
    ((1, "bindings", 0, "field"), "label", "LABEL_ALIAS"),
    ((1, "bindings", 0, "field"), "TARGET", "LABEL_ALIAS"),
    ((1, "bindings", 0, "field"), "order_id", "LABEL_ALIAS"),
    ((1, "bindings", 0, "source"), "unmapped", "UNKNOWN_SOURCE"),
    ((1, "bindings", 0, "unit"), "mA", "UNIT_MISMATCH"),
    ((1, "bindings", 0, "sampling_hz"), 1, "RATE_MISMATCH"),
    ((1, "bindings", 0, "representation"), "mean", "RAW_SEQUENCE_REQUIRED"),
    ((1, "bindings", 0, "representation"), "count", "RAW_SEQUENCE_REQUIRED"),
    ((1, "bindings", 0, "representation"), "unknown", "UNKNOWN_REPRESENTATION"),
    ((1, "bindings"), [], "MISSING_BINDING"),
])
def test_unlabeled_waveform_still_needs_approved_traceable_raw_evidence(path, value, code):
    pair = _unlabeled()
    _set(pair, path, value)
    assert code in [i["code"] for i in assess_unlabeled(*pair) if i["severity"] == "BLOCK"]


def test_unlabeled_exploration_does_not_invent_order_in_tabular_rows():
    cards, obs, _ = _case(False)
    obs["label"] = None
    assert "SEQUENCE_REQUIRED" in [i["code"] for i in assess_unlabeled(cards["data"], obs)]
