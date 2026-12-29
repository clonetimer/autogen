"""Undirected candidates from synchronized TRAIN observations only.

Support gates are exploratory heuristics. A link neither identifies a cause
nor proves that two channels come from the same transducer. Missing values
are pairwise omitted and never close a gap in the time axis.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations
import re

import numpy as np

from ..composition.protocol import _array, _check, _enum, _int, _object
from ..industrial_contracts.contracts import IDENT
from ..io import digest

_SCHEMA = "phm.autogen.mechanism-observations.v1"
_ROWS, _COLS = 150_000, 32
_PAIRS, _STEPS, _GROUPS = 64, 32, 16
_NOTES = {
    "exact": "同单位通道在训练段所有成对有效点上同值。建议成组遮挡。",
    "near": "同单位通道的读数接近，且短时变化一致。建议成组遮挡。",
    "level": "读数水平存在相关性，需复核共同工况。",
    "increment": "段内相邻增量存在相关性，需复核短时同步性。",
    "both": "读数水平与段内相邻增量都存在相关性。",
    "slow": "分段或分块均值相关，增量相关未达门槛或证据不足。",
}


def _require(ok, code):
    if not ok:
        raise ValueError("MECHANISM_OBSERVATIONS_" + code)


def _labels(ids, units):
    _require(type(ids) is list and 1 <= len(ids) <= _COLS
             and all(type(k) is str and IDENT.fullmatch(k) for k in ids)
             and len(set(k.casefold() for k in ids)) == len(ids), "IDS")
    _require(type(units) is list and len(units) == len(ids)
             and all(type(u) is str and u.strip() and len(u) <= 64
                     and not re.search(r"[\ud800-\udfff]", u) for u in units), "UNITS")


def _correlation(a, b, minimum):
    if len(a) < minimum:
        return None, None
    # Remove a local anchor before centering. A repeated decimal stays constant.
    a, b = a-a[0], b-b[0]
    a, b = a-a.mean(), b-b.mean()
    sa, sb = np.sqrt(np.mean(a*a)), np.sqrt(np.mean(b*b))
    if min(sa, sb) <= 1e-12:
        return None, None
    return float(np.clip(np.mean(a*b)/(sa*sb), -1, 1)), float(min(sa, sb))


def _slow(a, b, valid, starts, sizes, blocks):
    # One vote per adequately supported segment, e.g. a full hydraulic cycle.
    count = np.add.reduceat(valid.astype(np.int64), starts)
    keep = (count >= 8) & (4*count >= 3*sizes)
    if keep.sum() >= _GROUPS:
        def averages(v):
            return np.add.reduceat(np.where(valid, v, 0.), starts)[keep] / count[keep]
        return int(keep.sum()), _correlation(averages(a), averages(b), _GROUPS)[0], "segment"
    # Too few runs. Use complete nonoverlapping 32-row blocks within each run.
    good = blocks[valid[blocks].all(axis=1)]
    if len(good) < _GROUPS:
        return len(good), None, "block32"
    x, y = a[good].mean(axis=1), b[good].mean(axis=1)
    return len(good), _correlation(x, y, _GROUPS)[0], "block32"


def _scale(m, n, same_unit):
    r, dr, slow = m["r"], m["difference_r"], m["slow_r"]
    if same_unit and 10*m["pairs"] >= 9*n:
        if m["max_error_sd"] == 0:
            return "exact"
        if (r >= .9999 and m["rmse_sd"] <= .02 and m["max_error_sd"] <= .10
                and dr is not None and dr >= .80):
            return "near"
    level = abs(r) >= .70
    if dr is not None and abs(dr) >= .70:
        return "both" if level else "increment"
    if slow is not None and abs(slow) >= .80:
        return "slow"
    return "level" if level else None


def _pairs(x, ids, units, seg):
    adjacent = seg[1:] == seg[:-1]
    starts = np.r_[0, np.flatnonzero(~adjacent)+1]
    sizes = np.diff(np.r_[starts, len(x)])
    origin = np.repeat(starts, sizes)
    idx = np.arange(len(x))
    begin = idx[((idx-origin) % 32 == 0) & (idx+31 < np.repeat(starts+sizes, sizes))]
    blocks = begin[:, None] + np.arange(32)
    finite = np.isfinite(x)
    for i, j in combinations(range(len(ids)), 2):
        valid = finite[:, i] & finite[:, j]
        count = int(valid.sum())
        if count < _PAIRS or 2*count < len(x):
            continue
        a, b = x[:, i], x[:, j]
        av, bv = a[valid], b[valid]
        r, sd = _correlation(av, bv, _PAIRS)
        if r is None:
            continue
        use = adjacent & valid[:-1] & valid[1:]
        dr = _correlation(np.diff(a)[use], np.diff(b)[use], _STEPS)[0]
        groups, sr, method = _slow(a, b, valid, starts, sizes, blocks)
        error = np.abs(av-bv)/sd
        metrics = dict(pairs=count, r=r, difference_pairs=int(use.sum()), difference_r=dr,
                       slow_groups=groups, slow_r=sr, slow_method=method,
                       rmse_sd=float(np.sqrt(np.mean(error**2))), max_error_sd=float(error.max()))
        scale = _scale(metrics, len(x), units[i] == units[j])
        if scale is not None:
            yield dict(kind="alias" if scale in ("exact", "near") else "association",
                       left=ids[i], right=ids[j], metrics=dict(**metrics, scale=scale),
                       note=_NOTES[scale])


def discover(ids, units, values, segments, *, train_end):
    """Discover associations on [0, train_end), with no inspection of later values.

    Require 64 paired observations, >=50% coverage and both SDs >1e-12.
    |r|>=.70 on levels or on >=32 adjacent increments, or |r|>=.80 on
    >=16 paired segment/block means. Alias candidates need equal units
    and >=90% coverage. Near matches additionally need r>=.9999, positive
    increment r>=.80, RMS/max errors <=2%/10% of the smaller level SD.
    """
    _labels(ids, units)
    _require(type(train_end) is int and 1 <= train_end <= _ROWS, "TRAIN_END")
    try:
        _require(train_end <= len(values) == len(segments) <= _ROWS, "LENGTH")
        x, seg = np.asarray(values[:train_end]), np.asarray(segments[:train_end])
    except (TypeError, IndexError, OverflowError) as exc:
        raise ValueError("MECHANISM_OBSERVATIONS_ARRAY") from exc
    _require(x.shape == (train_end, len(ids)) and x.dtype.kind in "fiu"
             and not np.ma.isMaskedArray(values)
             and not np.isinf(x).any() and not ((x < -1e12) | (x > 1e12)).any(), "VALUES")
    _require(seg.shape == (train_end,) and seg.dtype.kind in "iu"
             and not np.ma.isMaskedArray(segments)
             and seg[0] >= 0 and int(seg[-1]) < 2**63
             and (seg[1:] >= seg[:-1]).all(), "SEGMENTS")
    x = np.array(x, dtype="<f8", order="C", copy=True)
    x[np.isnan(x)] = np.nan  # Normalize NaN payloads for stable digests.
    seg = np.ascontiguousarray(seg, dtype="<i8")
    signature = digest([ids, units, train_end, sha256(x).hexdigest(), sha256(seg).hexdigest()])
    result = dict(schema=_SCHEMA, scope="TRAIN_ONLY", ids=ids.copy(), units=units.copy(),
                  train_end=train_end, train_sha256=signature, links=list(_pairs(x, ids, units, seg)))
    return {**result, "artifact_sha256": digest(result)}


def _schema():
    token = {"type": "string", "pattern": IDENT.pattern}
    hash_rule = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
    corr = {"type": "number", "minimum": -1, "maximum": 1}
    optional_corr = {"anyOf": [{"const": None}, corr]}
    error = {"type": "number", "minimum": 0, "maximum": 2e24}
    metrics = _object(dict(pairs=_int(_PAIRS, _ROWS), r=corr, difference_pairs=_int(0, _ROWS),
                           difference_r=optional_corr, slow_groups=_int(0, _ROWS), slow_r=optional_corr,
                           slow_method=_enum("segment", "block32"), scale=_enum(*_NOTES),
                           rmse_sd=error, max_error_sd=error))
    link = _object(dict(left=token, right=token, kind=_enum("association", "alias"),
                        metrics=metrics, note=_enum(*_NOTES.values())))
    return _object(dict(schema=_enum(_SCHEMA), scope=_enum("TRAIN_ONLY"),
                        ids=_array(token, 1, _COLS), units=_array({"type": "string"}, 1, _COLS),
                        train_end=_int(1, _ROWS), train_sha256=hash_rule,
                        links=_array(link, 0, _COLS*(_COLS-1)//2), artifact_sha256=hash_rule))


def validate_observations(result):
    """Check structure, support, classification and integrity. A digest cannot attest provenance."""
    _check(result, _schema(), "observations")
    ids, units, n = result["ids"], result["units"], result["train_end"]
    _labels(ids, units)
    previous = (-1, -1)
    for link in result["links"]:
        _require(link["left"] in ids and link["right"] in ids, "REFERENCE")
        i, j = ids.index(link["left"]), ids.index(link["right"])
        _require(i < j and (i, j) > previous, "PAIR_ORDER")
        previous = (i, j)
        m = link["metrics"]
        p, d, g = m["pairs"], m["difference_pairs"], m["slow_groups"]
        group_size = 8 if m["slow_method"] == "segment" else 32
        _require(n <= p*2 <= 2*n and d < p and group_size*g <= p
                 and (d >= _STEPS or m["difference_r"] is None)
                 and (g >= _GROUPS or m["slow_r"] is None)
                 and (m["slow_method"] != "segment" or g >= _GROUPS)
                 and m["rmse_sd"] <= m["max_error_sd"]*(1+1e-12), "SUPPORT")
        scale = _scale(m, n, units[i] == units[j])
        _require(scale == m["scale"] and link["note"] == _NOTES[scale]
                 and (link["kind"] == "alias") == (scale in ("exact", "near")), "CLASSIFICATION")
        if scale == "exact":
            _require(m["r"] >= 1-1e-12 and (m["difference_r"] is None
                                            or m["difference_r"] >= 1-1e-12), "EXACT")
    _require(result["artifact_sha256"] == digest({k: v for k, v in result.items()
                                                if k != "artifact_sha256"}), "HASH")
    return result
