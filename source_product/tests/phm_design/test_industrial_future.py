"""Known-device replay is explicitly distinct from independent holdout scoring."""
from hashlib import sha256

import pytest

from examples.industrial_phm.make_example import make_example
from phm_design.industrial import fit_project
from phm_design.industrial.future import replay_future
from phm_design.industrial.telemetry import read_windows
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.json_io import read_json


@pytest.fixture(scope="module")
def pump(tmp_path_factory):
    root = tmp_path_factory.mktemp("future") / "pump"
    make_example(root, "pump")
    model = fit_project(root)
    cal = model.calibrate(read_json(root / "calibration.json"), root / "calibration")
    run = dict(read_json(root / "run.json"), physical_id="pump_1")
    return root, model, cal, run


def test_future_replay_never_relaxes_physical_holdout(pump):
    root, model, cal, card = pump
    csv = root / "observations.csv"
    before = cal.receipt
    for view in (model, cal):
        with pytest.raises(ContractRejected, match="TRAINING_DEVICE_REUSED"):
            view.replay(card, csv)
        ordinary = view.replay(read_json(root / "run.json"), csv)
        result = replay_future(view, card, csv, embargo_seconds=3600)
        assert result["scope"] == "KNOWN_DEVICE_FUTURE_ONLY"
        assert not result["independent_validation"]
        assert result["windows"] == ordinary["windows"]
        assert result["events"] == ordinary["events"]
        assert result["future_boundary"] == {
            "last_protected_end_utc": "2026-01-01T00:01:48Z",
            "embargo_seconds": 3600,
            "earliest_start_utc": "2026-01-01T01:01:48Z",
            "observed_start_utc": "2026-01-03T00:00:00Z",
        }
        assert result["windows"][6]["model_prediction"] is not None
        assert ("calibrated" in result["windows"][6]) == (view is cal)
        with pytest.raises(ContractRejected, match="TRAINING_DEVICE_REUSED"):
            view.replay(card, csv)
    assert before == cal.receipt


@pytest.mark.parametrize("embargo", [True, None, 0, -1, 1., "1", 10**40])
def test_positive_whole_seconds_required(pump, embargo):
    root, _, cal, card = pump
    with pytest.raises(ContractRejected, match="EMBARGO"):
        replay_future(cal, card, root / "observations.csv", embargo_seconds=embargo)


@pytest.mark.parametrize(("changes", "reason"), [
    (dict(physical_id="pump_7"), "UNKNOWN_TRAIN_DEVICE_OR_CONTEXT"),
    (dict(physical_id="pump_cal_0"), "UNKNOWN_TRAIN_DEVICE_OR_CONTEXT"),
    (dict(environment_id="untrained"), "UNKNOWN_TRAIN_DEVICE_OR_CONTEXT"),
    (dict(session_id="session_r000"), "SESSION_REUSED"),
    (dict(source_sha256="0"*64), "CSV_SHA256"),
    (dict(units={"pressure": "Pa"}), "UNIT_MISMATCH"),
    (dict(label="NORMAL"), "INVALID_RUN_CARD"),
])
def test_known_context_and_unlabelled_run_required(pump, changes, reason):
    root, _, cal, card = pump
    with pytest.raises(ContractRejected, match=reason):
        replay_future(cal, {**card, **changes}, root / "observations.csv", embargo_seconds=1)


@pytest.mark.parametrize("role", ["train", "calibration"])
def test_raw_and_reformatted_windows_blocked_even_on_other_device(pump, tmp_path, role):
    root, _, cal, card = pump
    row = read_json(root / (role + ".json"))["records"][-1]
    assert row["physical_id"] != card["physical_id"]
    original = root / role / (row["record_id"] + ".csv")
    with pytest.raises(ContractRejected, match="BYTES_REUSED"):
        replay_future(cal, dict(card, source_sha256=row["source_sha256"]), original,
                      embargo_seconds=1)
    copy = tmp_path / "renamed.csv"
    copy.write_bytes(original.read_bytes().replace(b"\n", b"\r\n"))
    updated = dict(card, source_sha256=sha256(copy.read_bytes()).hexdigest())
    with pytest.raises(ContractRejected, match="SIGNAL_REUSED"):
        replay_future(cal, updated, copy, embargo_seconds=1)


def test_excluded_history_extends_all_modes_and_uses_exact_clock(pump):
    root, _, cal, card = pump
    path = root / "observations.csv"
    prior = dict(read_json(root / "audit.json")["records"][-1], physical_id="pump_1",
                 environment_id="idle", end_utc="2026-01-02T23:59:00Z")

    def replay(**changes):
        return replay_future(cal, card, path, embargo_seconds=60,
                             excluded_records=[{**prior, **changes}])

    assert replay()["future_boundary"]["earliest_start_utc"] == "2026-01-03T00:00:00Z"
    for end in ("2026-01-02T23:59:00.000001Z", "2026-01-03T00:00:10Z"):
        with pytest.raises(ContractRejected, match="EMBARGO_OR_TIME_REWIND"):
            replay(end_utc=end)
    with pytest.raises(ContractRejected, match="SESSION_REUSED"):
        replay(session_id="replay")
    with pytest.raises(ContractRejected, match="BYTES_REUSED"):
        replay(physical_id="other", source_sha256=card["source_sha256"])
    with pytest.raises(ContractRejected, match="HISTORY_INTERVAL"):
        replay(end_utc=prior["start_utc"])
    # Another device may use the same session name and have a later history.
    assert replay(physical_id="other", session_id="replay",
                  end_utc="2026-01-04T00:00:00Z")["window_count"] == 10
    last = read_windows(path, card, single=False, **cal._params)[-1]
    with pytest.raises(ContractRejected, match="SIGNAL_REUSED"):
        replay_future(cal, card, path, embargo_seconds=60,
                      excluded_signals=iter([last.signal_sha256]))


@pytest.mark.parametrize("options", [
    {"excluded_records": [None]}, {"excluded_records": {}},
    {"excluded_signals": ["not-a-hash"]}, {"excluded_signals": None},
])
def test_fail_closed_on_malformed_history(pump, options):
    root, _, cal, card = pump
    with pytest.raises(ContractRejected, match="FUTURE_HISTORY"):
        replay_future(cal, card, root / "observations.csv", embargo_seconds=1, **options)


def test_temporal_replay_honours_calibration_and_prior_minimum(tmp_path):
    root = tmp_path / "compressor"
    make_example(root, "compressor")
    source = fit_project(root)
    manifest = read_json(root / "calibration.json")
    cal = source.calibrate(manifest, root / "calibration")
    card = read_json(root / "run.json")
    csv = root / "observations.csv"
    with pytest.raises(ContractRejected, match="INVALID_EMBARGO"):
        replay_future(cal, card, csv, embargo_seconds=3599)
    with pytest.raises(ContractRejected, match="SESSION_REUSED"):
        replay_future(cal, dict(card, session_id=manifest["records"][-1]["session_id"]),
                      csv, embargo_seconds=3600)
    result = replay_future(cal, card, csv, embargo_seconds=3600)
    assert result["windows"] == cal.replay(card, csv)["windows"]
    assert result["future_boundary"]["last_protected_end_utc"] == manifest["records"][-1]["end_utc"]
    replay_future(source, card, csv, embargo_seconds=130000)
    with pytest.raises(ContractRejected, match="EMBARGO_OR_TIME_REWIND"):
        replay_future(cal, card, csv, embargo_seconds=130000)
