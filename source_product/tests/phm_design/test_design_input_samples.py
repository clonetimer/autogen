"""Safety boundary between declared observation sources and model features."""
import hashlib
from pathlib import Path

import pytest

from phm_design.design_input.samples import read_split
from phm_design.industrial import telemetry
from phm_design.industrial_contracts import ContractRejected

HEADER = "record_id,physical_id,session_id,environment_id,start_utc,end_utc"
TAB = HEADER + ",target,flow,temp\n"
SEQ = HEADER + ",target\n"
T0 = "2026-01-01T00:00:00Z"
T1 = "2026-01-01T00:00:01Z"
T2 = "2026-01-01T00:00:02Z"
R0 = f"r0,unitA,s0,normal,{T0},{T1}"
R1 = f"r1,unitA,s1,normal,{T1},{T2}"
TABLE = TAB + R0 + ",ok,1,12.25\n"
WAVE = f"clock,flow,temp\n{T0},1,12.25\n2026-01-01T00:00:00.500Z,2,13\n"


def _contract(kind="classification", *, sequence=False):
    task = {"kind": kind, "target": "status"}
    if kind in ("classification", "anomaly_detection"):
        task.update(labels=["ok", "bad"], healthy_label="ok")
    spec = {"layout": "tabular", "channels": [{"name": "flow"}, {"name": "temp"}]}
    if sequence:
        spec.update(layout="sequence", time_field="clock", window_samples=2)
        for channel in spec["channels"]:
            channel["sampling_hz"] = 2
    return {"task": task, "input": spec}


def _signals(root, wave=WAVE, row=R0):
    (root / "train.csv").write_text(SEQ + row + ",ok\n", encoding="utf-8")
    signals = root / "signals"
    signals.mkdir()
    (signals / "r0.csv").write_bytes(wave.encode("utf-8"))
    return signals


def test_only_requested_split_is_opened_and_only_declared_values_reach_model(tmp_path, monkeypatch):
    signals = _signals(tmp_path)
    # A protected index and an unreferenced signal must not even be opened.
    (tmp_path / "validation.csv").write_bytes(b"\xff")
    (signals / "r1.csv").write_bytes(b"\xff")
    allowed = {tmp_path / "train.csv", signals / "r0.csv"}
    original = Path.open

    def guarded(path, *args, **kwargs):
        assert path in allowed
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    records, values = read_split(tmp_path, _contract(sequence=True), "TRAIN")
    assert values == {"r0": [[1., 12.25], [2., 13.]]}
    assert records == [dict(
        role="TRAIN", record_id="r0", physical_id="unitA", session_id="s0",
        environment_id="normal", start_utc=T0, end_utc=T1, label="ok",
        source_sha256=hashlib.sha256(WAVE.encode("utf-8")).hexdigest(),
    )]


def test_same_table_features_allowed_with_touching_windows_and_other_label(tmp_path):
    # Inputs may arrive in arbitrary order. Equal features need not imply equal labels.
    (tmp_path / "train.csv").write_text(
        "\ufeff" + TAB + R1 + ",bad,1e0,12.250\n" + R0 + ",ok,1,12.25\n", encoding="utf-8"
    )
    rows, values = read_split(tmp_path, _contract(), "TRAIN")
    assert [r["label"] for r in rows] == ["bad", "ok"]
    assert values["r0"] == values["r1"] == [1.0, 12.25]
    assert rows[0]["source_sha256"] == rows[1]["source_sha256"]


@pytest.mark.parametrize("kind", ["regression", "forecasting", "remaining_life"])
def test_numeric_tasks_keep_censoring_out_of_features(tmp_path, kind):
    rul = kind == "remaining_life"
    header = TAB.replace("target", "target,event_observed") if rul else TAB
    target = "12.5,0" if rul else "-12.5"
    (tmp_path / "train.csv").write_text(header + R0 + f",{target},3,-0\n")
    rows, values = read_split(tmp_path, _contract(kind), "TRAIN")
    assert rows[0]["label"] == (12.5 if rul else -12.5)
    assert rows[0].get("event_observed") == (0 if rul else None)
    assert values == {"r0": [3., 0.]}


@pytest.mark.parametrize("target,field", [
    ("1,True", "event_observed"), ("1,2", "event_observed"), ("-1,0", "target"),
    ("nan,0", "target"), ("1e999,1", "target"),
])
def test_invalid_life_target(tmp_path, target, field):
    header = TAB.replace("target", "target,event_observed")
    (tmp_path / "train.csv").write_text(header + R0 + f",{target},3,4\n")
    with pytest.raises(ContractRejected, match="train.csv:2 " + field):
        read_split(tmp_path, _contract("remaining_life"), "TRAIN")


def test_unlabeled_has_no_label_role_or_censoring(tmp_path):
    file = tmp_path / "unlabeled.csv"
    file.write_text(HEADER + ",flow,temp\n" + R0 + ",1,2\n")
    records, values = read_split(tmp_path, _contract("remaining_life"), "UNLABELED")
    assert values == {"r0": [1., 2.]}
    assert set(records[0]) == {*HEADER.split(","), "source_sha256"}
    file.write_text(TABLE)
    with pytest.raises(ContractRejected, match="HEADER"):
        read_split(tmp_path, _contract(), "UNLABELED")


@pytest.mark.parametrize("kind,role", [
    ("classification", "CALIBRATION"), ("anomaly_detection", "TRAIN"),
    ("anomaly_detection", "CALIBRATION"),
])
def test_only_confirmed_healthy_allowed(tmp_path, kind, role):
    file = tmp_path / (role.lower() + ".csv")
    file.write_text(TABLE.replace("ok", "bad"))
    with pytest.raises(ContractRejected, match="HEALTHY"):
        read_split(tmp_path, _contract(kind), role)
    file.write_text(TABLE)
    rows, _ = read_split(tmp_path, _contract(kind), role)
    assert rows[0]["role"] == role and rows[0]["label"] == "ok"


@pytest.mark.parametrize("text,reason", [
    (TAB, "EMPTY"),
    (TABLE.replace("target", "role"), "HEADER"),
    (TABLE.replace("flow,temp", "temp,flow"), "HEADER"),
    (TABLE.replace("flow,temp", "temp,temp"), "HEADER"),
    (TABLE.replace("flow,temp", "flow,temp,role"), "HEADER"),
    (TABLE.replace("r0", "../r0"), "ID"),
    (TABLE.replace("unitA", "A" * 97), "ID"),
    (TABLE.replace("s0", "s 0"), "ID"),
    (TABLE.replace("ok", "other"), "LABEL"),
    (TABLE.replace("ok", '"ok'), "INPUT_CSV"),
    (TABLE.replace(T0, T1), "TIME"),
    (TABLE.replace(T0, T0[:-1] + "+00:00"), "UTC"),
    (TABLE.replace(T0, T0.replace("01-01", "02-30")), "UTC"),
    (TABLE.replace("12.25", "NaN"), "train.csv:2 temp"),
    (TABLE.replace("12.25", "1e13"), "train.csv:2 temp"),
    (TABLE.replace("12.25", " 1"), "train.csv:2 temp"),
    (TABLE.replace("12.25", "1,2"), "WIDTH"),
    (TABLE + R1.replace("r1", "r0") + ",ok,5,6\n", "DUPLICATE_ID"),
    (TABLE + R1.replace(T1, T0) + ",ok,5,6\n", "OVERLAP"),
])
def test_index_is_strict(tmp_path, text, reason):
    (tmp_path / "train.csv").write_text(text, encoding="utf-8")
    with pytest.raises(ContractRejected, match=reason):
        read_split(tmp_path, _contract(), "TRAIN")


@pytest.mark.parametrize("field", ["ROLE", "Status", "Target", "event_observed", "PHYSICAL_ID", "TEMP"])
def test_forbidden_features_even_if_declared(tmp_path, field):
    contract = _contract()
    contract["input"]["channels"][0]["name"] = field
    with pytest.raises(ContractRejected, match="FIELD"):
        read_split(tmp_path, contract, "TRAIN")


@pytest.mark.parametrize("row,wave,location", [
    (R0, WAVE.replace("temp", "target"), "signals/r0.csv:1 temp"),
    (R0, WAVE.replace("temp", "role"), "signals/r0.csv:1 temp"),
    (R0, WAVE.replace("temp", "temp,target"), "signals/r0.csv:1 CSV"),
    (R0, WAVE.replace("12.25", "NaN"), "signals/r0.csv:2 temp"),
    (R0, WAVE.replace("2,13", "1e15,13"), "signals/r0.csv:3 flow"),
    (R0, WAVE.replace(".500Z", ".501Z"), "signals/r0.csv:3 clock"),
    (R0, WAVE.split(".500Z")[0] + ".500Z,2\n", "signals/r0.csv:3 CSV"),
    (R0, WAVE.splitlines(keepends=True)[0], "signals/r0.csv:2 clock"),
    (R0.replace(T1, T2), WAVE, "signals/r0.csv:3 end_utc"),
])
def test_bad_wave_locates_file_line_and_field(tmp_path, row, wave, location):
    _signals(tmp_path, wave, row)
    with pytest.raises(ContractRejected, match=location):
        read_split(tmp_path, _contract(sequence=True), "TRAIN")


@pytest.mark.parametrize("mode,reason", [
    ("bytes", "DUPLICATE_BYTES"), ("encoding", "DUPLICATE_SIGNAL"), ("shift", "SHIFTED_COPY"),
])
def test_copied_waveforms_cannot_create_devices(tmp_path, mode, reason):
    signals = _signals(tmp_path)
    second = R1 if mode == "shift" else R0.replace("r0", "r1")
    second = second.replace("unitA", "unitB")
    with (tmp_path / "train.csv").open("a") as f:
        f.write(second + ",ok\n")
    wave = {"bytes": WAVE, "encoding": WAVE.replace("12.25", "12.250"),
            "shift": WAVE.replace("00:00:00", "00:00:01")}[mode]
    (signals / "r1.csv").write_bytes(wave.encode())
    with pytest.raises(ContractRejected, match=reason):
        read_split(tmp_path, _contract(sequence=True), "TRAIN")


@pytest.mark.parametrize("link", ["root", "index", "signals", "wave"])
def test_symlinks_rejected(tmp_path, link):
    root = tmp_path / "bundle"
    root.mkdir()
    signals = _signals(root)
    selected = {"root": root, "index": root / "train.csv", "signals": signals,
                "wave": signals / "r0.csv"}[link]
    destination = tmp_path / "elsewhere"
    selected.rename(destination)
    selected.symlink_to(destination, target_is_directory=destination.is_dir())
    with pytest.raises(ContractRejected, match="ROOT|FILE"):
        read_split(root, _contract(sequence=True), "TRAIN")


def test_encoding_role_and_budgets(tmp_path, monkeypatch):
    file = tmp_path / "train.csv"
    file.write_bytes(TABLE.encode() + b"\xff")
    with pytest.raises(ContractRejected, match="UTF8"):
        read_split(tmp_path, _contract(), "TRAIN")
    with pytest.raises(ContractRejected, match="ROLE"):
        read_split(tmp_path, _contract(), "../validation")
    file.write_text(TABLE)
    monkeypatch.setattr(telemetry, "MAX_VALUES", 1)
    with pytest.raises(ContractRejected, match="SIZE"):
        read_split(tmp_path, _contract(), "TRAIN")
    monkeypatch.setattr(telemetry, "MAX_BYTES", 8)
    with pytest.raises(ContractRejected, match="SIZE"):
        read_split(tmp_path, _contract(), "TRAIN")


def test_generic_table_classification_can_omit_healthy_label_except_for_calibration(tmp_path):
    contract = _contract()
    del contract["task"]["healthy_label"]
    (tmp_path / "train.csv").write_text(TABLE)
    (tmp_path / "calibration.csv").write_text(TABLE)
    records, _ = read_split(tmp_path, contract, "TRAIN")
    assert records[0]["label"] == "ok"
    with pytest.raises(ContractRejected, match="task.healthy_label"):
        read_split(tmp_path, contract, "CALIBRATION")


@pytest.mark.parametrize("rates", [(2, 4), (1e-30, 1e-30)])
def test_fixed_window_ingestion_requires_shared_supported_rate(tmp_path, rates):
    contract = _contract(sequence=True)
    for channel, rate in zip(contract["input"]["channels"], rates):
        channel["sampling_hz"] = rate
    with pytest.raises(ContractRejected, match="sampling_hz"):
        read_split(tmp_path, contract, "TRAIN")


def test_shifted_constant_channel_values_can_recur(tmp_path):
    wave = WAVE.replace("2,13", "1,12.25")
    signals = _signals(tmp_path, wave)
    second = R1.replace("unitA", "unitB")
    with (tmp_path / "train.csv").open("a") as f:
        f.write(second + ",ok\n")
    (signals / "r1.csv").write_text(wave.replace("00:00:00", "00:00:01"))
    _, values = read_split(tmp_path, _contract(sequence=True), "TRAIN")
    assert values["r0"] == values["r1"]


def test_reject_signal_changed_between_hash_and_parse(tmp_path, monkeypatch):
    _signals(tmp_path)
    original = telemetry.read_windows

    def swap(path, *args, **kwargs):
        path.write_text(WAVE.replace("2,13", "2,14"))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(telemetry, "read_windows", swap)
    with pytest.raises(ContractRejected, match="SHA256_MISMATCH"):
        read_split(tmp_path, _contract(sequence=True), "TRAIN")
