"""Bind operator notes to a fixed queue without inventing labels or training data.

Digests detect accidental mismatches. They do not authenticate the reviewer,
the cited evidence or the original equipment identity.
"""
from __future__ import annotations

from ..composition.protocol import _array, _check, _document, _enum, _object, _when
from ..industrial.telemetry import MAX_WINDOWS, utc
from ..industrial_contracts.contracts import HASH, IDENT
from ..io import digest


_STATES = ("UNKNOWN", "RECHECK", "CONFIRMED")
_KEYS = ("record_id", "physical_id", "source_sha256")
_STAMP = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"


def _identity():
    return {key: {"type": "string", "pattern": (HASH if key == "source_sha256" else IDENT).pattern}
            for key in _KEYS}


def annotation_schema():
    """Return a fresh Draft 2020-12 schema. Time order and joins need the review."""
    row = _object({
        **_identity(),
        "status": _enum(*_STATES),
        "finding": {"type": "string", "maxLength": 1024, "description": "复核发现，按原义记录，不预设故障类别"},
        "reference": {"type": "string", "maxLength": 128, "description": "独立证据标识，已确认记录之间不得复用"},
        "reviewer": {"type": "string", "maxLength": 128, "description": "复核人员标识"},
        "confirmed_utc": {"type": "string", "pattern": "^(?:" + _STAMP + ")?$",
                          "description": "填写时精确到秒，采用 UTC，不能早于观测窗口结束"},
    })
    row["allOf"] = [_when("status", "CONFIRMED", **{
        key: {"pattern": r"\S"} for key in ("finding", "reference", "reviewer", "confirmed_utc")})]
    return _document("annotations", "无标签波形人工复核记录", {
        "review_sha256": {"type": "string", "pattern": HASH.pattern},
        "records": _array(row, 1, MAX_WINDOWS),
    })


def _queue(review):
    """Verify the review digest and the identities needed for the one-to-one join."""
    if type(review) is not dict or review.get("schema") != "phm.autogen.wave-review.v1":
        raise ValueError("ANNOTATION_REVIEW_FORMAT: 需要波形复核清单")
    if review.get("review_sha256") != digest(
            {k: v for k, v in review.items() if k != "review_sha256"}):
        raise ValueError("ANNOTATION_REVIEW_DIGEST: 原始复核清单内容已变化")
    required = {**_identity(), "end_utc": {"type": "string"}}
    queue = review.get("queue")
    _check(queue, _array({"type": "object", "properties": required,
                          "required": list(required)}, 1, MAX_WINDOWS), "/queue")
    indexed = {}
    for row in queue:
        rid = row["record_id"]
        if rid in indexed:
            raise ValueError(f"ANNOTATION_QUEUE_DUPLICATE: 清单内记录重复 {rid}")
        utc(row["end_utc"])
        indexed[rid] = row
    return indexed


def blank_annotations(review):
    """Include every queued record, including those with insufficient peers."""
    rows = [{**{key: row[key] for key in _KEYS}, "status": "UNKNOWN", "finding": "",
             "reference": "", "reviewer": "", "confirmed_utc": ""}
            for row in _queue(review).values()]
    return dict(schema="phm.autogen.annotations.v1", review_sha256=review["review_sha256"],
                records=rows)


def check_annotations(review, annotations):
    """Check completeness of the file separately from completeness of human review."""
    pending = _queue(review)
    _check(annotations, annotation_schema(), "/annotations")
    if annotations["review_sha256"] != review["review_sha256"]:
        raise ValueError("ANNOTATION_REVIEW_MISMATCH: 复核记录与原始清单不匹配")
    counts = dict.fromkeys(_STATES, 0)
    references = set()
    for row in annotations["records"]:
        rid = row["record_id"]
        original = pending.pop(rid, None)
        if not original:
            raise ValueError(f"ANNOTATION_UNEXPECTED_RECORD: 重复或不属于清单的记录 {rid}")
        if any(row[key] != original[key] for key in _KEYS):
            raise ValueError(f"ANNOTATION_SOURCE_MISMATCH: 设备或波形摘要不匹配 {rid}")
        stamp = row["confirmed_utc"]
        if stamp and utc(stamp) < utc(original["end_utc"]):
            raise ValueError(f"ANNOTATION_TOO_EARLY: 复核时间早于窗口结束 {rid}")
        if row["status"] == "CONFIRMED":
            ref = row["reference"].strip()
            if ref in references:
                raise ValueError(f"ANNOTATION_REFERENCE_REUSE: 确认依据重复 {rid}")
            references.add(ref)
        counts[row["status"]] += 1
    if pending:
        raise ValueError(f"ANNOTATION_INCOMPLETE: 缺少 {len(pending)} 条记录，未复核请保留 UNKNOWN")
    result = dict(schema="phm.autogen.annotation-check.v1", status="VALID",
                  review_sha256=review["review_sha256"], annotations_sha256=digest(annotations),
                  records=len(annotations["records"]), counts=counts,
                  complete=counts["CONFIRMED"] == len(annotations["records"]),
                  training_ready=False, production_approved=False)
    return {**result, "check_sha256": digest(result)}
