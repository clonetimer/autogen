"""Alignment and timing tests on generated, headerless scans."""
from hashlib import sha256
import json

import numpy as np
import pytest

from phm_design.discovery.clock import load_series
from phm_design.io import digest


def _source(**changes):
    return {"file": "a.csv", "group": "axial", "channels": ["alpha"], **changes}


def _write(folder, stamps, *, second=False):
    source = _source(file="b.csv", group="radial", channels=["beta", "gamma"]) if second else _source()
    rows = [f"{s},{i},{-i}" if second else f"{s},{i + 0.5}" for i, s in enumerate(stamps)]
    (folder / source["file"]).write_bytes(("\r\n".join(rows) + "\r\n").encode("utf-8-sig"))
    return source


def test_time_wrap_source_order_clock_identity_and_json(tmp_path):
    stamps = ["59:57.5", "59:58.5", "59:59.5", "00:00.5", "00:01.5", "00:03.5", "00:04.5"]
    a, b = _write(tmp_path, stamps), _write(tmp_path, stamps, second=True)
    elapsed, values, segments, audit = load_series(tmp_path, [b, a])
    assert elapsed.tolist() == [0, 1, 2, 3, 4, 6, 7]
    assert values.tolist() == [[i, -i, i+0.5] for i in range(len(stamps))]
    assert elapsed.dtype == values.dtype == np.float64
    assert np.issubdtype(segments.dtype, np.integer)
    assert segments.tolist() == [0, 0, 0, 0, 0, 1, 1]
    assert audit["channels"] == ["beta", "gamma", "alpha"]
    assert audit["train_end"] == 4 and audit["records"] == len(stamps)
    assert audit["span_s"] == 7 and audit["median_interval_s"] == 1 and audit["nominal_hz"] == 1
    assert audit["wraps"] == 1 and audit["wrap_right_rows"] == [4] and audit["segments"] == 2
    assert audit["clock_sha256"] == digest(stamps)
    assert audit["train_clock_sha256"] == digest(stamps[:4])
    assert not audit["absolute_time_known"] and not audit["whole_hour_loss_detectable"]
    assert audit["breaks"] == [dict(left_row=5, right_row=6, interval_s=2, direction="long")]
    assert audit["files"] == [{**s, "sha256": sha256((tmp_path / s["file"]).read_bytes()).hexdigest()}
                              for s in (b, a)]
    assert audit == json.loads(json.dumps(audit, allow_nan=False))


def test_elapsed_boundaries_and_outside_by_one_nanosecond(tmp_path):
    t = ["1000", "1004", "1008", "1011", "1016", "1018.999999999", "1024", "1028"]
    args = dict(clock="elapsed_seconds", train_end=3)
    elapsed, _, segments, info = load_series(tmp_path, [_write(tmp_path, t)], **args)
    assert elapsed[0] == 0 and elapsed[-1] == 28
    assert info["wraps"] == 0 and info["modulo_s"] is None
    assert info["regular_interval_s"] == [3, 5]
    assert segments.tolist() == [0, 0, 0, 0, 0, 1, 2, 2]
    assert [v["direction"] for v in info["breaks"]] == ["short", "long"]


def test_trailing_clock_never_controls_training_cadence(tmp_path):
    prefix = ["0", "1", "2", "4", "5"]
    a = _write(tmp_path, [*prefix, "8", "11", "14", "17", "20", "23"])
    _, _, ids1, first = load_series(tmp_path, [a], clock="elapsed_seconds", train_end=len(prefix))
    _write(tmp_path, [*prefix, "6", "7", "8", "9", "10", "11"])
    _, _, ids2, second = load_series(tmp_path, [a], clock="elapsed_seconds", train_end=len(prefix))
    assert first["median_interval_s"] == second["median_interval_s"] == 1
    assert first["train_clock_sha256"] == second["train_clock_sha256"]
    assert first["clock_sha256"] != second["clock_sha256"]
    assert ids1[:5].tolist() == ids2[:5].tolist() == [0, 0, 0, 1, 1]
    assert first["segments"] == 8 and second["segments"] == 2


def test_decimal_time_origin_and_inclusive_half_nanosecond_median(tmp_path):
    stamps = ["2000000000.000000000", "2000000000.000000003", "2000000000.000000007",
              "2000000000.000000011", "2000000000.000000016"]
    elapsed, _, seg, info = load_series(tmp_path, [_write(tmp_path, stamps)], clock="elapsed_seconds")
    assert elapsed.tolist() == [0, 3e-9, 7e-9, 11e-9, 16e-9]
    assert info["median_interval_s"] == 3.5e-9
    assert seg.tolist() == [0, 0, 0, 0, 1]


def test_irregular_prefix_preserves_singletons(tmp_path):
    src = _write(tmp_path, ["0", "1", "6", "9", "12"])
    _, _, seg, info = load_series(tmp_path, [src], clock="elapsed_seconds")
    assert info["median_interval_s"] == 3
    assert seg.tolist() == [0, 1, 2, 2, 2]


def test_wrap_is_provisional_and_large_steps_are_always_audited(tmp_path):
    src = _write(tmp_path, ["12:00.0", "12:01.0", "12:02.0", "12:01.0", "12:02.0"])
    _, _, seg, info = load_series(tmp_path, [src])
    assert info["wrap_right_rows"] == [4] and info["time_basis"] == "minimum_positive_modulo"
    assert info["breaks"] == [dict(left_row=3, right_row=4, interval_s=3599, direction="long")]
    assert seg.tolist() == [0, 0, 0, 1, 1]


def test_unknown_clock_mode_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="CLOCK_MODE"):
        load_series(tmp_path, [_source()], clock="auto")


@pytest.mark.parametrize("tail", [[], ["00:04"], ["00:04.00", "00:05.0"], ["00:03.0", "00:04.0", "00:05.0"]])
def test_never_align_by_approximate_time_or_truncate(tmp_path, tail):
    prefix = ["00:00.0", "00:01.0", "00:02.0"]
    a = _write(tmp_path, [*prefix, "00:03.0", "00:04.0"])
    b = _write(tmp_path, [*prefix, *tail], second=True)
    with pytest.raises(ValueError, match="CLOCK_ALIGNMENT"):
        load_series(tmp_path, [a, b])


def test_alignment_rejects_equivalent_time_with_changed_spelling(tmp_path):
    stamps = ["00:00.0", "00:01.0", "00:02.0", "00:03.0", "00:04.0"]
    a = _write(tmp_path, stamps)
    b = _write(tmp_path, stamps[:-1] + ["00:04.00"], second=True)
    with pytest.raises(ValueError, match="CLOCK_ALIGNMENT"):
        load_series(tmp_path, [a, b])


@pytest.mark.parametrize("timestamp", [
    "60:00.0", "00:60.0", "01:1.0", " 00:01.0", "00:03.1234567891", "3.0", "", "time", "NaN"
])
def test_invalid_modulo_timestamp(tmp_path, timestamp):
    source = _write(tmp_path, ["00:00.0", "00:01.0", "00:02.0", timestamp, "00:04.0"])
    with pytest.raises(ValueError, match="CLOCK_FORMAT"):
        load_series(tmp_path, [source])


@pytest.mark.parametrize("clock,last,code", [
    ("minute_second", "00:02.000", "CLOCK_DUPLICATE"),
    ("elapsed_seconds", "1.5", "CLOCK_REVERSED"),
    ("elapsed_seconds", "2", "CLOCK_DUPLICATE"),
    ("elapsed_seconds", "-5", "CLOCK_FORMAT"),
    ("elapsed_seconds", "inf", "CLOCK_FORMAT"),
])
def test_reject_zero_or_backward_or_ambiguous_steps(tmp_path, clock, last, code):
    start = ["0", "1", "2"] if clock == "elapsed_seconds" else ["00:00.0", "00:01.0", "00:02.0"]
    with pytest.raises(ValueError, match=code):
        load_series(tmp_path, [_write(tmp_path, start + [last])], clock=clock, train_end=3)


@pytest.mark.parametrize("payload", [
    b"00:03.0,1,2", b"00:03.0,", b"00:03.0,nan", b"00:03.0,+Inf", b"00:03.0,1e9999",
    b"00:03.0, 2", b"00:03.0,\xff", b'"00:03.0,1', b"", b"00:03.0,9e12",
])
def test_invalid_sample_never_skipped(tmp_path, payload):
    (tmp_path / "a.csv").write_bytes(b"00:00.0,1\n00:01.0,1\n00:02.0,2\n"+payload+b"\n00:04.0,1")
    with pytest.raises(ValueError):
        load_series(tmp_path, [_source()])


@pytest.mark.parametrize("config", [
    [], None, [{}], [_source(prefix="x")], [_source(file="../a.csv")], [_source(file="/a.csv")],
    [_source(file=r"C:\a.csv")], [_source(file="..")], [_source(file=None)], [_source(group="1 a")],
    [_source(channels=[])], [_source(channels=["x", "X"])], [_source(channels=None)],
    [_source(channels=["a"+str(i) for i in range(17)])],
    [_source(), _source(file="b.csv", group="axial", channels=["beta"])],
    [_source(), _source(file="a.csv", group="radial", channels=["beta"])],
    [_source(), _source(file="b.csv", group="radial", channels=["alpha"])],
])
def test_invalid_declarations_fail_before_io(config, tmp_path):
    with pytest.raises(ValueError, match="CLOCK_"):
        load_series(tmp_path, config)


@pytest.mark.parametrize("train_end", [0, 1, 2, 6, True, 3.5])
def test_invalid_training_prefix(tmp_path, train_end):
    src = _write(tmp_path, ["0", "1", "2", "3", "4"])
    with pytest.raises(ValueError, match="CLOCK_TRAIN_END"):
        load_series(tmp_path, [src], clock="elapsed_seconds", train_end=train_end)


def test_row_limit(tmp_path):
    (tmp_path/"a.csv").write_text("1,2\n"*100001, encoding="utf8")
    with pytest.raises(ValueError, match="CLOCK_SIZE"):
        load_series(tmp_path, [_source()], clock="elapsed_seconds")


def test_no_symlink_reads(tmp_path):
    src = _write(tmp_path, ["0", "1", "2", "3", "4"])
    link = tmp_path / "other.csv"
    try:
        link.symlink_to(tmp_path / "a.csv")
        (tmp_path/"subdir").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("Cannot create symlinks on this platform")
    with pytest.raises(ValueError, match="INPUT_FILE"):
        load_series(tmp_path, [{**src, "file": link.name}], clock="elapsed_seconds")
    with pytest.raises(ValueError, match="CLOCK_ROOT"):
        load_series(tmp_path/"subdir", [src], clock="elapsed_seconds")
