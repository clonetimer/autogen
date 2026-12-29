"""Annotation records are a bound queue, not a source of automatic labels."""
from copy import deepcopy
import json

import pytest

from phm_design.io import digest
from phm_design.semantics.annotations import annotation_schema, blank_annotations, check_annotations


def _review():
    review = dict(schema="phm.autogen.wave-review.v1", input_sha256="9" * 64, records=15,
                  queue=[dict(record_id=f"wave_{i}", physical_id=f"asset_{i}",
                              source_sha256=str(i) * 64, end_utc="2026-05-01T08:00:01.000000Z",
                              selection=selection, values=[[i], [i + 1]])
                         for i, selection in enumerate(("contrast", "coverage", "insufficient"))])
    return {**review, "review_sha256": digest(review)}


def _confirmed():
    doc = blank_annotations(_review())
    for i, row in enumerate(doc["records"]):
        row.update(status="CONFIRMED", finding="已查阅点检记录，同步核对电流与温度。",
                   reviewer="检修组 A", reference=f"点检-{i}", confirmed_utc="2026-05-01T08:00:01Z")
    return doc


def test_all_unknown_even_for_contrast_and_sparse_peers():
    r = _review()
    before = deepcopy(r)
    doc = blank_annotations(r)
    assert r == before and len(doc["records"]) == len(r["queue"]) == 3
    assert "values" not in json.dumps(doc)
    assert all(row["status"] == "UNKNOWN" and not row["finding"] for row in doc["records"])
    first = check_annotations(r, doc)
    assert first["counts"] == dict(UNKNOWN=3, RECHECK=0, CONFIRMED=0)
    assert not first["complete"] and not first["training_ready"]
    assert first["review_sha256"] == r["review_sha256"] and first["annotations_sha256"] == digest(doc)
    assert first.pop("check_sha256") == digest(first)


def test_unordered_valid_file_and_partial_confirmations():
    doc = _confirmed()
    doc["records"].reverse()
    report = check_annotations(_review(), doc)
    assert report["complete"] and not report["training_ready"] and not report["production_approved"]
    doc["records"][0].update(status="RECHECK", reference="点检-1", confirmed_utc="")
    doc["records"][1].update(status="UNKNOWN", reference="点检-0")
    before = deepcopy(doc)
    assert check_annotations(_review(), doc)["counts"] == dict(UNKNOWN=1, RECHECK=1, CONFIRMED=1)
    assert doc == before


@pytest.mark.parametrize("key", ["finding", "reviewer", "reference", "confirmed_utc"])
@pytest.mark.parametrize("blank", ["", " \t ", None, 1, False])
def test_confirmed_requires_all_evidence(key, blank):
    doc = _confirmed()
    doc["records"][0][key] = blank
    with pytest.raises(ValueError):
        check_annotations(_review(), doc)


@pytest.mark.parametrize("stamp", ["2026-05-01T08:00:00Z", "2026-05-01T08:00:02+00:00",
                                   "2026-02-30T10:10:00Z", "2026-05-01T08:00:02.1Z",
                                   "2026-05-01T08:00:03Z\n", "2026-05-01T25:01:00Z"])
def test_time_is_real_utc_seconds_at_or_after_end(stamp):
    doc = _confirmed()
    doc["records"][1]["confirmed_utc"] = stamp
    with pytest.raises(ValueError):
        check_annotations(_review(), doc)


@pytest.mark.parametrize("field,value", [("record_id", "wave_1"), ("record_id", "other"),
                                          ("physical_id", "asset_2"), ("source_sha256", "a" * 64),
                                          ("status", "NORMAL"), ("severity", 2),
                                          ("target", "OK"), ("reference", "  点检-1 ")])
def test_no_rebinding_duplicates_or_model_targets(field, value):
    doc = _confirmed()
    doc["records"][0][field] = value
    with pytest.raises(ValueError):
        check_annotations(_review(), doc)


def test_incomplete_or_mismatched_queue():
    doc = _confirmed()
    doc["records"].pop()
    with pytest.raises(ValueError, match="INCOMPLETE"):
        check_annotations(_review(), doc)
    doc["review_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="REVIEW_MISMATCH"):
        check_annotations(_review(), doc)
    r = _review()
    r["queue"][1]["values"] = [[0]]
    for call in [lambda: blank_annotations(r), lambda: check_annotations(r, _confirmed())]:
        with pytest.raises(ValueError, match="REVIEW_DIGEST"):
            call()
    r["queue"] *= 2
    r.pop("review_sha256")
    r["review_sha256"] = digest(r)
    with pytest.raises(ValueError, match="QUEUE_DUPLICATE"):
        blank_annotations(r)


def test_schema_is_fresh_and_closed():
    schema = annotation_schema()
    assert schema["$schema"].endswith("2020-12/schema")
    assert not schema["additionalProperties"]
    assert not schema["properties"]["records"]["items"]["additionalProperties"]
    schema["properties"].clear()
    assert "records" in annotation_schema()["properties"]
