"""Temporary TRAIN examples only. These tests do not certify field measurements."""
import csv
from datetime import datetime, timedelta
import hashlib
import json

import numpy as np
import pytest

from scripts import check_mechanism_field as field


def _stamp(i):
    return (datetime(2026, 1, 1) + timedelta(seconds=i)).isoformat() + "Z"


@pytest.fixture
def sample(tmp_path):
    root = tmp_path / "field"
    field.template(root)
    card = json.loads((root / "manifest.json").read_text())
    card.update(as_of_utc=_stamp(1000), observation_source="TRAIN-test-hist",
                label_source="TRAIN-test-lab", delta_kind="independent_sensor",
                devices=[dict(physical_id=f"pump{i}", group_id=f"group{i}", delta_sensor_id=f"probe{i}")
                         for i in range(2)])
    cycles, signals = [], []
    for i, unit in enumerate(card["devices"]):
        for j in range(9):
            start = 20 * j
            key = ["TRAIN", unit["physical_id"], unit["group_id"], f"c{j}"]
            bad = j == 8
            cycles.append(key + [_stamp(start), _stamp(start+16), str(int(bad)),
                                 _stamp(start+7) if bad else "", "independent_reference",
                                 f"test-{i}-{j}", _stamp(start+17)])
            for t in range(16):
                inlet = str(40 + i + j * .01)
                active = 2 <= t < 13
                delta = .02 + (1 if active else 0) + (0.8 if bad and active and t >= 7 else 0)
                signals.append(key + [_stamp(start+t), _stamp(start+t+1), inlet,
                                      str(float(inlet) - int(active)), str(delta), inlet, str(int(active))])

    def save():
        for name, rows, header in [("cycles.csv", cycles, field.CYCLES),
                                   ("signals.csv", signals, field.SIGNALS)]:
            path = root / name
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(rows)
            card["sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
        (root / "manifest.json").write_text(json.dumps(card), encoding="utf-8")
        return root

    return save, card, cycles, signals


def test_template_has_no_measurements_or_provenance(tmp_path):
    root = tmp_path / "new"
    field.main(["--template", str(root)])
    assert (root / "signals.csv").read_text().splitlines() == [",".join(field.SIGNALS)]
    assert not json.loads((root / "manifest.json").read_text())["observation_source"]
    with pytest.raises(ValueError):
        field.load_train(root)
    with pytest.raises(FileExistsError):
        field.template(root)


def test_checked_train_and_anchor(sample, capsys):
    save, _, cycles, signals = sample
    cycles.reverse()
    signals.reverse()
    root = save()
    field.main([str(root)])
    report = json.loads(capsys.readouterr().out)
    assert report["cycles"] == 18 and not report["training_performed"]
    groups = field.load_train(root, report["manifest_sha256"])
    assert set(groups) == {"pump0", "pump1"}
    for x, y in groups.values():
        assert x.shape == (9, 16, 5) and x.dtype == np.float32
        assert y.tolist() == [0] * 8 + [1] and y.dtype == np.int64
        assert np.array_equal(x[..., 0], x[..., 3])
    with pytest.raises(ValueError, match="ANCHOR"):
        field.load_train(root, "f" * 64)
    with (root / "signals.csv").open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="SHA256"):
        field.load_train(root)


@pytest.mark.parametrize("change,error", [
    (lambda c: c.update(role="FINAL"), "ROLE"),
    (lambda c: c.update(hz=True), "CHANNEL"),
    (lambda c: c["units"].update(delta="degC"), "CHANNEL"),
    (lambda c: c.update(label_source=c["observation_source"]), "SOURCE"),
    (lambda c: c.update(delta_kind="subtraction"), "SENSOR"),
    (lambda c: c["devices"].pop(), "DEVICES"),
    (lambda c: c["devices"][1].update(physical_id="PUMP0"), "IDENTITY"),
    (lambda c: c["devices"][1].update(group_id="group0"), "IDENTITY"),
    (lambda c: c["devices"][1].update(delta_sensor_id="probe0"), "IDENTITY"),
    (lambda c: c.update(as_of_utc=_stamp(150)), "LABEL_TIME"),
])
def test_invalid_metadata(sample, change, error):
    save, card, _, _ = sample
    change(card)
    with pytest.raises(ValueError, match=error):
        field.load_train(save())


@pytest.mark.parametrize("table,row,field_name,value,error", [
    ("cycles", 0, "role", "VALIDATION", "ROLE"),
    ("signals", 0, "role", "FINAL", "ROLE"),
    ("cycles", 0, "group_id", "other", "IDENTITY"),
    ("signals", 0, "physical_id", "pump1", "IDENTITY"),
    ("cycles", 1, "cycle_id", "C0", "DUPLICATE"),
    ("cycles", 1, "start_utc", _stamp(10), "OVERLAP"),
    ("cycles", 1, "label", "-1", "LABEL"),
    ("cycles", 1, "label_method", "model_alarm", "LABEL"),
    ("cycles", 1, "reference_id", "test-0-0", "REFERENCE"),
    ("cycles", 1, "confirmed_utc", _stamp(21), "LABEL_TIME"),
    ("cycles", 8, "onset_utc", _stamp(163), "ONSET"),
    ("signals", 0, "timestamp_utc", _stamp(1), "SAMPLE"),
    ("signals", 0, "available_utc", _stamp(17), "ARRIVAL"),
    ("signals", 0, "T_in", "nan", "NUMERIC"),
    ("signals", 0, "delta", "1e100", "NUMERIC"),
    ("signals", 0, "backup", "41", "BACKUP"),
    ("signals", 5, "run", "0", "RUN"),
    ("signals", 5, "run", "2", "RUN"),
])
def test_bad_row_rejected_after_rehash(sample, table, row, field_name, value, error):
    save, _, cycles, signals = sample
    records, columns = (cycles, field.CYCLES) if table == "cycles" else (signals, field.SIGNALS)
    records[row][columns.index(field_name)] = value
    with pytest.raises(ValueError, match=error):
        field.load_train(save())


def test_waveform_duplicate_under_another_device(sample):
    save, _, _, signals = sample
    for i in range(16):
        signals[9*16+i][-5:] = signals[i][-5:]
    with pytest.raises(ValueError, match="DUPLICATE_WAVEFORM"):
        field.load_train(save())


def test_derived_delta_and_short_cycles(sample):
    save, _, _, signals = sample
    for row in signals[:8*16]:
        row[-3] = str(float(row[-5]) - float(row[-4]))
    with pytest.raises(ValueError, match="DERIVED_DELTA"):
        field.load_train(save())
    signals.pop(0)
    with pytest.raises(ValueError, match="SAMPLE"):
        field.load_train(save())


@pytest.mark.parametrize("index", [0, 8])
def test_insufficient_support(sample, index):
    save, _, cycles, signals = sample
    del cycles[index]
    del signals[16*index:16*(index+1)]
    with pytest.raises(ValueError, match="SUPPORT"):
        field.load_train(save())


def test_field_train_api_matches_health_reference(sample):
    pytest.importorskip("torch")
    from phm_design.mechanism_calibration import fit_reference

    save, *_ = sample
    reference = fit_reference(field.load_train(save()))
    assert reference["healthy_cycles"] == 16
    assert set(reference["devices"]) == {"pump0", "pump1"}
    for records in reference["devices"].values():
        assert [r["cycle_index"] for r in records] == list(range(8))


def test_unapproved_manifest_stops_before_waveform_access(sample):
    save, card, _, _ = sample
    card["role"] = "FINAL"
    root = save()
    (root / "signals.csv").unlink()
    with pytest.raises(ValueError, match="ROLE"):
        field.load_train(root)


def test_reject_duplicate_json_and_label_column(sample):
    save, card, _, _ = sample
    root = save()
    path = root / "manifest.json"
    path.write_text('{"role":"TRAIN",' + path.read_text()[1:])
    with pytest.raises(ValueError, match="DUPLICATE_JSON_KEY"):
        field.load_train(root)
    signals = root / "signals.csv"
    signals.write_bytes(signals.read_bytes().replace(b",run", b",run,label", 1))
    card["sha256"]["signals.csv"] = hashlib.sha256(signals.read_bytes()).hexdigest()
    path.write_text(json.dumps(card))
    with pytest.raises(ValueError, match="HEADER"):
        field.load_train(root)
