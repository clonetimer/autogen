"""Only explicitly unlabelled windows enter raw waveform exploration."""
import csv
from pathlib import Path

import pytest

from examples.composition.paired import _cards
from phm_design.semantics.intake import load_unlabeled, unlabeled_headers


def _time(t):
    return f"2026-01-02T00:00:{t:09.6f}Z"


def _docs(adapter):
    data = _cards("phase")["data"]
    spec = data["input"]
    spec["window_samples"] = 2
    for c in spec["channels"]:
        c["sampling_hz"] = 2
    historian = adapter == "historian"
    obs = dict(schema="phm.autogen.observations.v1", adapter=adapter, as_of_utc=_time(3),
               label=None,
               sources=[dict(id="sensor", kind="historian" if historian else "waveform",
                             form="long_csv" if historian else "wave_csv", permission="approved",
                             availability="unknown", description="采集记录，无检修核实结果")],
               bindings=[dict(channel=c["name"], source="sensor", field=c["name"],
                              unit=c["unit"], representation="raw", sampling_hz=2, max_delay_s=None)
                         for c in spec["channels"]])
    return data, obs


def _write(path, fields, rows):
    with path.open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(fields)
        writer.writerows(rows)


def _raw(root, adapter, *, extra=False, point=None):
    templates = unlabeled_headers()
    historian = adapter == "historian"
    index = "unlabeled.windows.csv" if historian else "unlabeled.csv"
    keys = templates[index]
    rec = ["r1", "machine1", "session1", "rated", _time(0), _time(1)]
    if extra:
        keys.append("target")
        rec.append("NORMAL")
    _write(root / index, keys, [rec])
    if historian:
        fields = templates["unlabeled.points.csv"]
        points = [
            ["machine1", "sensor", tag, _time(i / 2), _time(3), 2 * i + j, unit, "GOOD"]
            for i in range(2) for j, (tag, unit) in enumerate([("motor_current", "A"), ("screw_speed", "rpm")])]
        if point:
            key, value = point
            points[2][fields.index(key)] = value
        _write(root / "unlabeled.points.csv", fields, reversed(points))
    else:
        (root / "signals").mkdir()
        _write(root / "signals" / "r1.csv", ["time_utc", "motor_current", "screw_speed"],
               [[_time(0), 0, 1], [_time(.5), 2, 3]])


@pytest.mark.parametrize("adapter", ["historian", "v7"])
def test_only_raw_bytes_accessed_no_truth_or_implicit_health(adapter, tmp_path, monkeypatch):
    data, obs = _docs(adapter)
    _raw(tmp_path, adapter)
    allowed = ({"unlabeled.windows.csv", "unlabeled.points.csv"} if adapter == "historian"
               else {"unlabeled.csv", "signals/r1.csv"})
    for name in ["contract.json", "train.csv", "train.points.csv", "train.orders.csv",
                 "validation.csv", "unlabeled.availability.csv", "unlabeled.orders.csv"]:
        (tmp_path / name).write_bytes(b"not authorized")
    real_open, opened = Path.open, set()

    def guarded(path, *args, **kwargs):
        if path.is_relative_to(tmp_path):
            name = path.relative_to(tmp_path).as_posix()
            assert name in allowed
            opened.add(name)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    rows, values, audit = load_unlabeled(data, obs, tmp_path)
    assert opened == allowed
    assert values == {"r1": [[0., 1.], [2., 3.]]}
    assert len(rows) == audit["records"] == audit["devices"] == 1
    assert rows[0]["role"] == audit["role"] == "UNLABELED"
    assert all(k not in rows[0] for k in ["label", "target", "healthy", "order_id"])
    assert audit["reference_hashes"] == [] and audit["label_source"] is None
    assert audit["max_confirmation_lag_s"] is None and audit["labels_after_decision"] == 0
    assert audit["deployment_timing_verified"] is False
    if adapter == "historian":
        assert audit["point_quality_checked"] and audit["arrival_scope"] == "point"
        assert audit["receipts"] == 4 and audit["max_observed_delay_s"] == 3
    else:
        assert not audit["point_quality_checked"] and audit["arrival_scope"] == "unknown"
        assert audit["receipts"] == 0 and audit["max_observed_delay_s"] is None


@pytest.mark.parametrize("adapter", ["v7", "historian"])
def test_forbid_target_column_and_missing_windows(adapter, tmp_path):
    docs = _docs(adapter)
    (tmp_path / "train.csv").write_text("do not fall back")
    with pytest.raises(ValueError, match="INPUT_FILE.*unlabeled"):
        load_unlabeled(*docs, tmp_path)
    _raw(tmp_path, adapter, extra=True)
    with pytest.raises(ValueError, match="INPUT_HEADER"):
        load_unlabeled(*docs, tmp_path)


@pytest.mark.parametrize("adapter", ["v7", "historian"])
def test_no_future_windows_even_without_deployment_deadline(adapter, tmp_path):
    data, obs = _docs(adapter)
    obs["as_of_utc"] = _time(.999999)
    _raw(tmp_path, adapter)
    with pytest.raises(ValueError, match="WINDOW_AFTER_AS_OF"):
        load_unlabeled(data, obs, tmp_path)


@pytest.mark.parametrize("field,value,error", [
    ("available_utc", _time(3.000001), "ARRIVAL_AFTER_AS_OF"),
    ("available_utc", _time(.499999), "ARRIVAL_BEFORE_EVENT"),
    ("quality", "UNVERIFIED", "POINT_QUALITY"),
    ("unit", "mA", "UNIT_MISMATCH"),
    ("field", "target", "UNMAPPED_POINT"),
    ("time_utc", _time(.6), "OFF_GRID"),
])
def test_historian_requires_point_evidence(field, value, error, tmp_path):
    _raw(tmp_path, "historian", point=(field, value))
    with pytest.raises(ValueError, match=error):
        load_unlabeled(*_docs("historian"), tmp_path)


def test_exploration_remains_offline_when_receipts_exceed_declared_delay(tmp_path):
    data, obs = _docs("historian")
    for b in obs["bindings"]:
        b["max_delay_s"] = .01
    _raw(tmp_path, "historian")
    _, _, audit = load_unlabeled(data, obs, tmp_path)
    assert audit["max_observed_delay_s"] == 3
    assert not audit["deployment_timing_verified"]


def test_check_permissions_before_source_access(tmp_path):
    data, obs = _docs("v7")
    obs["sources"][0]["permission"] = "denied"
    with pytest.raises(ValueError, match="PERMISSION"):
        load_unlabeled(data, obs, tmp_path)
