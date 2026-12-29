"""Point-in-time supervision and field export adapters, no training dependencies."""
import csv
from hashlib import sha256

import pytest

from examples.composition.paired import _cards
from phm_design.io import digest
from phm_design.semantics.intake import headers, load_batch


def stamp(offset):
    return f"2026-01-02T00:00:{offset:09.6f}Z"


def _case(adapter="historian", table=False):
    cards = _cards("phase")
    spec = cards["data"]["input"]
    if table:
        cards["data"]["input"] = {"layout": "tabular", "channels": spec["channels"]}
    else:
        spec["window_samples"] = 2
    for c in spec["channels"]:
        c.pop("sampling_hz")
        if not table:
            c["sampling_hz"] = 2
    form = "long_csv" if adapter == "historian" else ("table_csv" if table else "wave_csv")
    obs = dict(
        schema="phm.autogen.observations.v1", adapter=adapter, as_of_utc=stamp(5),
        sources=[dict(id="plc", kind="plc", form=form, permission="approved",
                      availability="online", description="同步导出"),
                 dict(id="maintenance", kind="work_order", form="event_csv", permission="approved",
                      availability="offline", description="检修复核")],
        bindings=[dict(channel=c["name"], source="plc", field=f"现场点-{i}", unit=c["unit"],
                       representation="snapshot" if table else "raw", max_delay_s=.3 if table else .8,
                       **({} if table else {"sampling_hz": 2}))
                  for i, c in reversed(list(enumerate(spec["channels"])))],
        label=dict(source="maintenance", field="target", verification="confirmed"),
    )
    needs = dict(schema="phm.autogen.needs.v1", target=cards["task"]["task"]["target"],
                 decision="窗口结束后", action="复核负荷峰", decision_delay_s=.3, horizon_s=0,
                 requirements=[dict(id="primary", priority="required", channels=["motor_current"],
                                    information="tabular_value" if table else "last_value",
                                    min_samples=1, min_hz=0, rationale="核对采样")])
    return cards, obs, needs


def _write(path, header, data):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(data)


def _tables():
    fields = headers()
    windows = [[f"w{i}", "pump", "session", "rated", stamp(i), stamp(i + 1)] for i in range(2)]
    points = [["pump", "plc", f"现场点-{j}", stamp(i / 2), stamp(i / 2 + .8),
               10 * i + j, ("A", "rpm")[j], "GOOD"] for i in range(4) for j in range(2)]
    orders = [[str(712 + i), "pump", f"w{i}", "maintenance", stamp(5), "CONFIRMED", label]
              for i, label in enumerate(["EARLY", "LATE"])]
    receipts = [[f"w{i}", "pump", stamp(i + 1.3), "maintenance", str(712 + i), stamp(5), "CONFIRMED"]
                for i in range(2)]
    return {k: [dict(zip(fields["train." + k + ".csv"], row, strict=True)) for row in rows]
            for k, rows in dict(windows=windows, points=points, orders=orders, availability=receipts).items()}


def _export(root, contents, role="train", *, v7=False, table=False):
    for k in (["availability"] if v7 else ["windows", "orders", "points"]):
        header = headers()["train." + k + ".csv"]
        _write(root / f"{role}.{k}.csv", header,
               [[r[c] for c in header] for r in reversed(contents[k])])
    if v7:
        header = headers()["train.windows.csv"] + ["target"]
        names = ["motor_current", "screw_speed"]
        idx = []
        for i, row in enumerate(contents["windows"]):
            data = [[stamp(i + j * .5), 20 * i + 10 * j, 20 * i + 10 * j + 1] for j in range(2)]
            item = [*row.values(), contents["orders"][i]["target"]]
            if table:
                item.extend(data[-1][1:])
            else:
                (root / "signals").mkdir(exist_ok=True)
                _write(root / "signals" / f"w{i}.csv", ["time_utc", *names], data)
            idx.append(item)
        _write(root / f"{role}.csv", header + (names if table else []), idx)


@pytest.mark.parametrize("role", ["TRAIN", "VALIDATION"])
@pytest.mark.parametrize("adapter,table", [("v7", True), ("v7", False), ("historian", False)])
def test_one_split_reordered_receipts_no_label_fields(tmp_path, role, adapter, table):
    cards, obs, needs = _case(adapter, table)
    _export(tmp_path, _tables(), role.lower(), v7=adapter == "v7", table=table)
    sibling = "validation" if role == "TRAIN" else "train"
    for suffix in ("", ".orders", ".availability", ".windows", ".points"):
        (tmp_path / f"{sibling}{suffix}.csv").write_bytes(b"malformed")
    rows, values, audit = load_batch(cards, obs, needs, tmp_path, role)
    assert values == ({"w0": [10, 11], "w1": [30, 31]} if table else
                      {"w0": [[0, 1], [10, 11]], "w1": [[20, 21], [30, 31]]})
    assert {r["record_id"]: r["label"] for r in rows} == {"w0": "EARLY", "w1": "LATE"}
    assert all(r["role"] == role and "order_id" not in r for r in rows)
    assert audit["adapter"] == adapter and audit["role"] == role
    assert audit["records"] == audit["labels_after_decision"] == 2
    assert audit["reference_hashes"] == sorted([digest("712"), digest("713")])
    assert audit["point_quality_checked"] == (adapter == "historian")
    assert audit["receipts"] == (8 if adapter == "historian" else 2)
    assert audit["max_observed_delay_s"] == (.3 if table else .8)
    assert audit["max_confirmation_lag_s"] == 4 and audit["devices"] == 1
    for name, sha in audit["files"].items():
        assert name.startswith(role.lower() + ".")
        assert sha == sha256((tmp_path / name).read_bytes()).hexdigest()


@pytest.mark.parametrize("name,field,update,code", [
    ("windows", "record_id", "../file", "WINDOW_ID"),
    ("windows", "record_id", "w1", "DUPLICATE_WINDOW"),
    ("windows", "end_utc", stamp(1.1), "WINDOW_DURATION"),
    ("windows", "start_utc", "2026-01-02T00:00:00+00:00", "INPUT_UTC"),
    ("orders", "order_id", "", "LABEL_REFERENCE"),
    ("orders", "order_id", "713", "AMBIGUOUS_FEEDBACK"),
    ("orders", "record_id", "w1", "AMBIGUOUS_FEEDBACK"),
    ("orders", "physical_id", "pump2", "LABEL_JOIN"),
    ("orders", "source", "plc", "LABEL_SOURCE"),
    ("orders", "target", "NEW", "INPUT_LABEL"),
    ("orders", "status", "SUSPECT", "UNCONFIRMED_LABEL"),
    ("orders", "confirmed_utc", stamp(.99), "LABEL_TIME"),
    ("orders", "confirmed_utc", stamp(5.000001), "LABEL_TIME"),
    ("points", "unit", "mA", "UNIT_MISMATCH"),
    ("points", "physical_id", "pump2", "UNASSIGNED_POINT"),
    ("points", "field", "unknown", "UNMAPPED_POINT"),
    ("points", "source", "maintenance", "UNMAPPED_POINT"),
    ("points", "value", "NaN", "INPUT_NUMBER"),
    ("points", "value", None, "INPUT_NUMBER"),
    ("points", "quality", "BAD", "POINT_QUALITY"),
    ("points", "time_utc", stamp(.01), "OFF_GRID"),
    ("points", "time_utc", stamp(2), "UNASSIGNED_POINT"),
    ("points", "available_utc", stamp(.800001), "DELAY_BOUND_EXCEEDED"),
    ("points", "available_utc", stamp(1.300001), "LATE_FEATURE"),
    ("availability", "reference_id", "713", "AMBIGUOUS_FEEDBACK"),
    ("availability", "available_utc", stamp(.499999), "ARRIVAL_BEFORE_EVENT"),
    ("availability", "available_utc", stamp(1.300001), "LATE_FEATURE"),
    ("availability", "confirmed_utc", stamp(5.000001), "LABEL_TIME"),
])
def test_reject_ambiguous_or_unavailable_inputs(tmp_path, name, field, update, code):
    contents = _tables()
    contents[name][0][field] = update
    v7 = name == "availability"
    _export(tmp_path, contents, v7=v7)
    with pytest.raises(ValueError, match=code):
        load_batch(*_case("v7" if v7 else "historian"), tmp_path)


@pytest.mark.parametrize("code", ["MISSING_POINT", "MISSING_FEEDBACK", "DUPLICATE_POINT",
                                  "AMBIGUOUS_WINDOW", "DECISION_AFTER_AS_OF", "ARRIVAL_BEFORE_EVENT"])
def test_complete_batch_required(tmp_path, code):
    contents = _tables()
    cards, obs, needs = _case()
    if code == "MISSING_POINT":
        contents["points"].pop()
    elif code == "MISSING_FEEDBACK":
        contents["orders"].pop(0)
    elif code == "DUPLICATE_POINT":
        contents["points"].append(contents["points"][0])
    elif code == "AMBIGUOUS_WINDOW":
        contents["windows"][1].update(start_utc=stamp(.9), end_utc=stamp(1.9))
    elif code == "DECISION_AFTER_AS_OF":
        obs["as_of_utc"] = stamp(2.29)
    else:
        contents["points"][2]["available_utc"] = stamp(.49)
    _export(tmp_path, contents)
    with pytest.raises(ValueError, match=code):
        load_batch(cards, obs, needs, tmp_path)


def test_reject_raw_before_reading_if_permission_unknown_or_role_invalid(tmp_path):
    cards, obs, needs = _case()
    obs["sources"][0]["permission"] = "unknown"
    with pytest.raises(ValueError, match="PERMISSION"):
        load_batch(cards, obs, needs, tmp_path)
    with pytest.raises(ValueError, match="INTAKE_ROLE"):
        load_batch(cards, obs, needs, tmp_path, "ALL")


def test_no_path_redirection_or_extra_target_column(tmp_path):
    _export(tmp_path, _tables())
    p = tmp_path / "train.points.csv"
    saved = tmp_path / "original.csv"
    p.rename(saved)
    p.symlink_to(saved)
    with pytest.raises(ValueError, match="INPUT_FILE"):
        load_batch(*_case(), tmp_path)
    p.unlink()
    p.write_bytes(saved.read_bytes().replace(b",quality", b",quality,target", 1))
    with pytest.raises(ValueError, match="INPUT_HEADER"):
        load_batch(*_case(), tmp_path)
