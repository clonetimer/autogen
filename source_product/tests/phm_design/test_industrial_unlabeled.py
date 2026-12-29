"""Unlabeled observations must be earlier, independent, label-free target acquisitions."""
from hashlib import sha256
import json
import shutil
from types import SimpleNamespace

import pytest

from examples.industrial_phm.make_adaptation import make_adaptation
from phm_design.industrial.telemetry import validate_monitor
from phm_design.industrial.unlabeled import load_unlabeled
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.contracts import _fingerprint
from phm_design.industrial_contracts.json_io import read_json


@pytest.fixture(scope="module")
def fleet(tmp_path_factory):
    root = tmp_path_factory.mktemp("adaptation") / "fleet"
    make_adaptation(root)
    return root


def _inputs(fleet, before="base", after="next"):
    old, new = fleet / before, fleet / after
    equipment, trial, policy = [read_json(old / (name + ".json"))
                                for name in ("equipment", "trial", "monitor")]
    hz, _ = validate_monitor(equipment, trial, policy)
    monitor = SimpleNamespace(
        _equipment=equipment, _params=dict(time_field=equipment["time_field"],
                                          policy=policy, channels=trial["input_channels"], hz=hz))
    added = read_json(new / "train.json")["records"][len(read_json(old / "train.json")["records"]):]
    return fleet / (after + "-unlabeled"), monitor, added


@pytest.mark.parametrize(("before", "after"), [("base", "next"), ("next", "bad")])
def test_load_binds_target_only_and_has_no_label_dependency(fleet, before, after):
    inputs = _inputs(fleet, before, after)
    root, _, new = inputs
    history = read_json(fleet / after / "calibration.json")["records"]
    rows, x, receipt = load_unlabeled(*inputs, history=iter(history))
    card = read_json(root / "unlabeled.json")
    assert rows == card["records"]
    assert receipt["manifest_sha256"] == _fingerprint(card)
    assert receipt["environment_id"] == "high_load"
    assert receipt["devices"] == sorted({r["physical_id"] for r in new})
    assert receipt["device_counts"] == {asset: 16 for asset in receipt["devices"]}
    assert len(rows) == len(x) == len(receipt["signal_sha256"]) == receipt["windows"] == 48
    assert all(len(window) == 32 and all(len(point) == 1 for point in window)
               for window in x.values())
    assert receipt["wave_sha256"] == {rid: _fingerprint(w) for rid, w in x.items()}
    assert all("role" not in r and "label" not in r for r in rows)
    for r in new:
        r.pop("label")
    assert load_unlabeled(*inputs) == (rows, x, receipt)


@pytest.fixture
def small(fleet, tmp_path):
    original, monitor, new = _inputs(fleet)
    path = tmp_path / "unlabeled.json"
    card = read_json(original / path.name)
    card["records"] = card["records"][:2]
    (tmp_path / "unlabeled").mkdir()
    for row in card["records"]:
        csv = "unlabeled/" + row["record_id"] + ".csv"
        shutil.copyfile(original / csv, tmp_path / csv)
    path.write_text(json.dumps(card), encoding="utf-8")
    return tmp_path, monitor, new[:4]


@pytest.mark.parametrize(("change", "match"), [
    (lambda d, a, b: d.update(label=None), "MANIFEST"),
    (lambda d, a, b: d.update(schema="phm.autogen.dataset.v1"), "MANIFEST"),
    (lambda d, a, b: d.update(equipment_id="other"), "EQUIPMENT"),
    (lambda d, a, b: d.update(records=[]), "RECORDS"),
    (lambda d, a, b: d.update(records=[a]), "WINDOWS_PER_DEVICE"),
    (lambda d, a, b: a.update(label=None), "FIELDS"),
    (lambda d, a, b: a.update(role="TRAIN"), "FIELDS"),
    (lambda d, a, b: a.update(path="another.csv"), "FIELDS"),
    (lambda d, a, b: a.update(record_id="../bad"), "IDENTIFIER"),
    (lambda d, a, b: a.update(physical_id=None), "IDENTIFIER"),
    (lambda d, a, b: a.update(source_sha256="x"), "SOURCE_SHA256"),
    (lambda d, a, b: a.update(source_sha256="0" * 64), "CSV_SHA256_MISMATCH"),
    (lambda d, a, b: a.update(physical_id="another"), "TARGET_MISMATCH"),
    (lambda d, a, b: a.update(environment_id="rated"), "TARGET_MISMATCH"),
    (lambda d, a, b: a.update(record_id=b["record_id"]), "DUPLICATE_ID"),
    (lambda d, a, b: a.update(source_sha256=b["source_sha256"]), "DUPLICATE_RECORD_BYTES"),
    (lambda d, a, b: a.update(end_utc=a["start_utc"]), "MUST_PRECEDE_TRAIN"),
    (lambda d, a, b: a.update(end_utc=b["end_utc"]), "OVERLAPPING_RECORDS"),
])
def test_schema_and_time_checks_fail_closed(small, change, match):
    path = small[0] / "unlabeled.json"
    card = read_json(path)
    change(card, *card["records"])
    path.write_text(json.dumps(card), encoding="utf-8")
    with pytest.raises(ContractRejected, match=match):
        load_unlabeled(*small)


def test_target_train_is_mandatory_and_only_one_environment_is_allowed(small):
    root, monitor, added = small
    for records in ([], [{**added[0], "role": "VALIDATION"}],
                    [{**added[0], "physical_id": []}]):
        with pytest.raises(ContractRejected, match="TRAIN_REQUIRED"):
            load_unlabeled(root, monitor, records)
    with pytest.raises(ContractRejected, match="SINGLE_ENVIRONMENT"):
        load_unlabeled(root, monitor, [*added, {**added[0], "environment_id": "other"}])
    with pytest.raises(ContractRejected, match="WINDOWS_PER_DEVICE"):
        load_unlabeled(root, monitor, [*added, {**added[0], "physical_id": "missing"}])


def test_earliest_train_not_last_or_first_in_manifest_controls_boundary(small):
    root, _, added = small
    first, last = read_json(root / "unlabeled.json")["records"]
    added[1]["start_utc"] = last["end_utc"]
    assert len(load_unlabeled(*small)[0]) == 2
    added[1]["start_utc"] = first["end_utc"]
    with pytest.raises(ContractRejected, match="MUST_PRECEDE_TRAIN"):
        load_unlabeled(*small)


@pytest.mark.parametrize("field", ["record_id", "session_id", "source_sha256"])
def test_historical_and_target_reuse_detected_even_without_labels(small, field):
    root, _, added = small
    row = read_json(root / "unlabeled.json")["records"][0]
    leaked = {**added[0], field: row[field]}
    with pytest.raises(ContractRejected, match="REUSED"):
        load_unlabeled(*small, history=[leaked])
    added[0] = leaked
    with pytest.raises(ContractRejected, match="REUSED"):
        load_unlabeled(*small)


def test_normalized_signal_reuse_checked(small):
    _, _, receipt = load_unlabeled(*small)
    with pytest.raises(ContractRejected, match="SIGNAL_REUSED"):
        load_unlabeled(*small, excluded_signals=iter(receipt["signal_sha256"].values()))


@pytest.mark.parametrize("leak_label", [True, False])
def test_csv_label_and_time_shifted_copies_rejected_even_with_fresh_hash(small, leak_label):
    path = small[0] / "unlabeled.json"
    card = read_json(path)
    a, b = card["records"]
    one, two = [small[0] / "unlabeled" / (r["record_id"] + ".csv") for r in (a, b)]
    if leak_label:
        data = two.read_text().replace("time_utc", "label")
    else:
        data = "\n".join(s.split(",")[0] + "," + t.split(",")[1]
                         for s, t in zip(two.read_text().splitlines(), one.read_text().splitlines(),
                                         strict=True)) + "\n"
    two.write_bytes(data.encode())
    b["source_sha256"] = sha256(two.read_bytes()).hexdigest()
    path.write_text(json.dumps(card), encoding="utf-8")
    with pytest.raises(ContractRejected, match="CSV_HEADER" if leak_label else "DUPLICATE_WAVEFORM"):
        load_unlabeled(*small)
