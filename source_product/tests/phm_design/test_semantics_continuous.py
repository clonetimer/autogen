"""Continuous exports use declared UTC, exact ordinals and complete windows only."""
from hashlib import sha256

import pytest

from examples.semantics.waveforms import _documents
from phm_design.composition.documents import load_file
from phm_design.semantics.continuous import split_csv
from phm_design.semantics.intake import load_unlabeled


ARGS = dict(physical_id="machine", session_id="s1", environment_id="load1",
            start_utc="2026-05-01T11:00:00Z")


@pytest.fixture()
def case(tmp_path):
    _documents(tmp_path)
    data = load_file(tmp_path / "cards/data.json")
    obs = load_file(tmp_path / "info/observations.json")
    obs["bindings"][0]["field"] = "水平"
    obs["bindings"][1]["field"] = "垂直"
    obs["bindings"].reverse()
    src = tmp_path / "scan.csv"
    src.write_text("sample_index,水平,垂直\n" + "".join(f"{i},{i},{i+2}\n" for i in range(256)),
                   encoding="utf-8-sig")
    return data, obs, src, tmp_path / "raw"


def test_timing_identity_and_no_labels(case):
    data, obs, src, root = case
    receipt = split_csv(*case, **ARGS)
    assert receipt["windows"] == 2 and receipt["samples"] == 256
    assert receipt["source_sha256"] == sha256(src.read_bytes()).hexdigest()
    assert receipt["role"] == "UNLABELED" and not receipt["deployment_timing_verified"]
    rows, values, audit = load_unlabeled(data, obs, root)
    assert receipt["index_sha256"] == audit["files"]["unlabeled.csv"]
    assert rows[0]["end_utc"] == rows[1]["start_utc"] == "2026-05-01T11:00:00.250000Z"
    assert rows[1]["end_utc"] == receipt["end_utc"] == "2026-05-01T11:00:00.500000Z"
    assert [v for r in rows for v in values[r["record_id"]]] == [[i, i + 2] for i in range(256)]
    assert all("label" not in r and r["session_id"] == "s1" for r in rows)
    assert receipt == split_csv(data, obs, src, root.parent / "again", **ARGS)
    with pytest.raises(FileExistsError):
        split_csv(*case, **ARGS)


@pytest.mark.parametrize("old,new,reason", [
    ("255,255,257\n", "", "INCOMPLETE_WINDOW"),
    ("0,0,2\n", "1,0,2\n", "SAMPLE_INDEX"),
    ("212,212,", "211,212,", "SAMPLE_INDEX"),
    ("212,212,", "212,NaN,", "INPUT_NUMBER"),
    ("水平,垂直", "垂直,水平", "INPUT_HEADER"),
    ("水平,垂直", "水平,垂直,target", "INPUT_HEADER"),
])
def test_never_publish_partial_or_reordered_input(case, old, new, reason):
    _, _, src, root = case
    src.write_text(src.read_text(encoding="utf-8-sig").replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        split_csv(*case, **ARGS)
    assert not root.exists()


@pytest.mark.parametrize("field,value,reason", [
    ("physical_id", "../other", "CONTINUOUS_ID"),
    ("start_utc", "", "INVALID_UTC"),
    ("start_utc", "2026-05-20T00:00:00Z", "WINDOW_AFTER_AS_OF"),
])
def test_requires_explicit_origin_and_known_asset(case, field, value, reason):
    with pytest.raises(ValueError, match=reason):
        split_csv(*case, **{**ARGS, field: value})
    assert not case[-1].exists()


def test_unauthorized_or_mismatched_unit(case):
    _, obs, src, _ = case
    src.unlink()
    obs["bindings"][0]["unit"] = "g"
    with pytest.raises(ValueError, match="UNIT_MISMATCH"):
        split_csv(*case, **ARGS)
    obs["sources"][0]["permission"] = "denied"
    with pytest.raises(ValueError, match="PERMISSION"):
        split_csv(*case, **ARGS)


def test_no_links_or_silent_clock_drift(case):
    data, obs, src, root = case
    link = src.with_name("redirect")
    link.symlink_to(src)
    with pytest.raises(ValueError, match="CONTINUOUS_PATH"):
        split_csv(data, obs, link, root, **ARGS)
    with pytest.raises(ValueError, match="CONTINUOUS_PATH"):
        split_csv(data, obs, src, link, **ARGS)
    for c in data["input"]["channels"] + obs["bindings"]:
        c["sampling_hz"] = 3
    with pytest.raises(ValueError, match="CLOCK_GRID"):
        split_csv(*case, **ARGS)
    assert not root.exists()
