"""Synthetic source fixtures for the optional public-data graph experiment."""

from datetime import datetime, timedelta
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import mechanism_sources as ms


def _sample(root, name, file, content):
    path = root / "samples" / name / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_optional_archives_are_explicit_and_unknown_case_fails(tmp_path):
    assert ms.samples(tmp_path, "chiller") is None
    assert ms.samples(tmp_path, "motor") is None
    for key in ("chiller", "motor"):
        with pytest.raises(ValueError, match="FILE"):
            ms.samples(tmp_path, key, **{key + "_zip": tmp_path / "absent.zip"})
    with pytest.raises(ValueError, match="UNKNOWN"):
        ms.samples(tmp_path, "../metro")


def test_hydraulic_whole_cycles_only(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "_CYCLES", 5)
    text = "cycle_id,sample_in_cycle,TS1,TS2,TS3,TS4\n"
    text += "".join(f"{i+1},{j},0.1,2,3,{j}\n" for i in range(5) for j in range(60))
    path = _sample(tmp_path, "hydraulic", "measurements.csv", text)
    ids, units, x, s, cut, _ = ms.samples(tmp_path, "hydraulic")
    assert ids == ["TS1", "TS2", "TS3", "TS4"] and units == ["°C"]*4
    assert cut == 180 and s[cut-1] != s[cut]
    np.testing.assert_array_equal(s, np.repeat(np.arange(5), 60))
    assert x.shape == (300, 4) and x[59,3] == 59 and x[60,3] == 0
    path.write_text(text.replace("3,48,", "4,48,"))
    with pytest.raises(ValueError, match="CYCLE_ORDER"):
        ms.samples(tmp_path, "hydraulic")


def _wind(folder):
    content = "utc,front,rear,stator,outside,inside,oil_in,oil,rpm,oil_p,wind,power\n"
    for t in ("06-30 23:20", "06-30 23:50", "07-01 00:00"):
        content += f"2021-{t}:00,1,NaN,3,4,5,6,7,8,9,10,9999\n"
    return _sample(folder, "wind", "WT1.csv", content)


def test_wind_one_unit_clock_cut_gap_and_missingness(tmp_path):
    _wind(tmp_path)
    _sample(tmp_path, "wind", "WT6.csv", "invalid,do not read\n")
    ids, units, values, segment, cut, _ = ms.samples(tmp_path, "wind")
    assert cut == 2 and values.shape == (3, 10) and "power" not in ids
    assert np.isnan(values[:,1]).all() and units[-3:] == ["RPM","bar","m/s"]
    assert values[:, -1].tolist() == [10.,10.,10.]
    assert segment.tolist() == [0,1,1]


@pytest.mark.parametrize("before,after,code", [
    ("23:50", "23:20", "WIND_ORDER"), ("23:50", "23:41", "WIND_TIME"),
    ("NaN", "inf", "WIND"), ("rear", "front", "HEADER"),
    ("9999", "9999,5", "WIDTH"), ("9999", "9"*8250, "ROW_SIZE"),
])
def test_wind_invalid_records(tmp_path, before, after, code):
    file = _wind(tmp_path)
    file.write_text(file.read_text().replace(before, after))
    with pytest.raises(ValueError, match=code):
        ms.samples(tmp_path, "wind")


def test_metro_relative_seconds_and_order(tmp_path):
    ids = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs"]
    config = dict(schema="phm.autogen.discovery.v1", title="test", context="test", label=None,
                  clock="elapsed_seconds", clock_note="seconds", time_confirmed=True, unit="bar",
                  sources=[dict(file="pressure.csv", group="p", channels=ids)], origin="measured",
                  channel_labels={k:k for k in ids}, group_labels=dict(p="Pressure"))
    file = _sample(tmp_path, "metro", "config.json", json.dumps(config))
    content = "".join(f"{i*10 + (10 if i>=500 else 0)},0,1,2,3,4\n" for i in range(12_000))
    _sample(tmp_path,"metro","pressure.csv",content)
    keys, units, x, s, cut, _ = ms.samples(tmp_path,"metro")
    assert cut == 7200 and keys == ids and units == ["bar"]*5 and x.shape == (12_000,5)
    assert s[499] == 0 and s[500] == 1
    ids.reverse()
    file.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="METRO_CONFIG"):
        ms.samples(tmp_path,"metro")


def test_motor_profile_and_digest(tmp_path, monkeypatch):
    path = tmp_path / "motor.zip"
    fields = [*ms._MOTOR, "profile_id"]
    rows = [",".join(fields)] + [("0,"*12)+"17"]*10 + [("123,"*12)+"18"]
    content = ("\n".join(rows)+"\n").encode()
    with ZipFile(path, "w") as z:
        z.writestr("measures_v2.csv",content)
    monkeypatch.setattr(ms, "_MOTOR_ROWS", 10)
    monkeypatch.setattr(ms, "_MOTOR_BYTES", len(content))
    with pytest.raises(ValueError, match="MOTOR_VERSION"):
        ms.samples(tmp_path, "motor", motor_zip=path)
    monkeypatch.setattr(ms, "_MOTOR_SHA256", sha256(content).hexdigest())
    ids, units, values, s, cut, _ = ms.samples(tmp_path, "motor", motor_zip=path)
    assert cut == 6 and len(s) == 10 and "profile_id" not in ids and not values.any()
    assert units[ids.index("pm")] == "℃" and units[ids.index("torque")] == "N·m"


def test_chiller_ranges_verify_hash_and_channel_alignment(tmp_path, monkeypatch):
    path = tmp_path/"archive.zip"
    ids = list(reversed(ms._CHILLER))
    header = ["Datetime", *ids, *(f"other_{k}" for k in range(77-len(ids)))]
    start = datetime(2018,1,1,1)
    content = ",".join(header)+"\n"
    for i in range(10):
        content += str(start+timedelta(minutes=i))+","+",".join(map(str,range(77)))+"\n"
    with ZipFile(path, "w") as z:
        z.writestr(ms._CHILLER_MEMBER,content)
    data = path.read_bytes()
    monkeypatch.setattr(ms, "_CHILLER_ROWS", 10)
    chunks = [(0,len(data)//2),(len(data)//2,len(data))]
    ranges = [(f"part-{j}",a,b,sha256(data[a:b]).hexdigest()) for j,(a,b) in enumerate(chunks)]
    for name,a,b,_ in ranges:
        (tmp_path/name).write_bytes(data[a:b])
    monkeypatch.setattr(ms, "_RANGES", ranges)
    names, units, x, s, cut, _ = ms.samples(tmp_path, "chiller", chiller_zip=tmp_path)
    assert x.shape == (10,15) and cut == 6 and len(s) == 10
    for key in ids:
        assert x[0,names.index(key)] == ids.index(key)
    assert units[:4] == ["GPM", "°F", "°F", "W"]
    (tmp_path/"part-0").write_bytes(b"x"*chunks[0][1])
    with pytest.raises(ValueError, match="CHILLER_RANGE"):
        ms.samples(tmp_path, "chiller", chiller_zip=tmp_path)
    with pytest.raises(ValueError, match="CHILLER_ZIP"):
        ms.samples(tmp_path, "chiller", chiller_zip=path)
