"""Self-supervised prediction of the next *recorded value change*.

The outcome is 1[x[t+1] != x[t]], not a device event or a fault label.
Equality is exact on the submitted numeric values. Recoding or rounding
can therefore change this task. Every call takes only its own partition.
"""
from __future__ import annotations

from hashlib import sha256

import numpy as np

from ..industrial_contracts.contracts import IDENT
from ..io import digest


_NAMES = ("base_rate", "by_level", "by_history")
_HISTORY = 4
_PRIOR = 8
_FIT = "phm.autogen.transition-models.v1"
_SELECT = "phm.autogen.transition-selection.v1"


def _arrays(x, segments, ids):
    x, segments = np.asarray(x), np.asarray(segments)
    if (x.ndim != 2 or not 1 <= x.shape[1] <= 16 or len(x) > 100_000
            or x.dtype.kind not in "iuf" or not np.isfinite(x).all()
            or (x.size and (x.min() < -1e12 or x.max() > 1e12))):
        raise ValueError("EVENTS_VALUES")
    if (segments.shape != (len(x),) or segments.dtype.kind not in "iu"
            or np.any(segments[1:] < segments[:-1]) or np.any(segments < 0)):
        raise ValueError("EVENTS_SEGMENTS")
    if (not isinstance(ids, (list, tuple)) or len(ids) != x.shape[1]
            or any(type(k) is not str or not IDENT.fullmatch(k) for k in ids)
            or len(set(k.casefold() for k in ids)) != len(ids)):
        raise ValueError("EVENTS_CHANNEL_IDS")
    values = np.ascontiguousarray(x, dtype="<f8")
    run = np.ascontiguousarray(segments, dtype="<u8")
    stamp = digest([list(ids), sha256(values).hexdigest(), sha256(run).hexdigest()])
    # Nondecreasing run IDs make equality at the endpoints sufficient.
    return values, run, np.flatnonzero(run[_HISTORY:] == run[:-_HISTORY]) + _HISTORY, stamp


def _targets(v, rows):
    # rows index the future outcomes. Features use only rows - 4 through rows - 1.
    a, b, c, d = (v[rows - i] for i in (4, 3, 2, 1))
    states = 4 * (a != b) + 2 * (b != c) + (c != d)
    return d, states, v[rows] != d


def _table(levels, keys, events):
    distinct, inv = np.unique(levels, return_inverse=True)
    bins = 8 * inv + keys
    n = np.bincount(bins, minlength=len(distinct)*8).reshape(-1, 8)
    k = np.bincount(bins[events], minlength=n.size).reshape(n.shape)
    return dict(levels=distinct.tolist(), counts=n.tolist(), changes=k.tolist(),
                base_rate=float(events.mean()))


def _probabilities(model, levels, keys):
    """Shrink each estimate to its parent. An empty cell uses its parent exactly."""
    n, k = np.asarray(model["counts"]), np.asarray(model["changes"])
    p = model["base_rate"]
    by_level = (k.sum(axis=1) + _PRIOR*p) / (n.sum(axis=1) + _PRIOR)
    by_history = (k + _PRIOR*by_level[:, None]) / (n + _PRIOR)
    # Reserve the last row for states never seen in a training context.
    support = np.asarray(model["levels"])
    ix = np.searchsorted(support, levels)
    unseen = (ix == len(support)) | (support[np.minimum(ix, len(support)-1)] != levels)
    ix[unseen] = len(support)
    predictions = dict(base_rate=np.full(len(ix), p),
                       by_level=np.append(by_level, p)[ix],
                       by_history=np.vstack([by_history, np.full(8, p)])[ix, keys])
    return predictions, int(unseen.sum())


def _seal(report):
    return {**report, "artifact_sha256": digest(report)}


def _verify(report, schema):
    if (type(report) is not dict or report.get("schema") != schema
            or report.get("artifact_sha256") != digest({k: v for k, v in report.items()
                                                       if k != "artifact_sha256"})):
        raise ValueError("EVENTS_SNAPSHOT_CHANGED")


def fit_events(x, segments, ids, *, min_rows=64):
    """Fit eligible channels in a [training rows, channels] matrix.

    Require 2..16 levels, >=60% repeats and >=20 pairs of each outcome
    among all within-segment adjacencies. After removing segment starts,
    require both outcomes and min_rows usable targets. The same minimum
    window count applies separately on validation and test.

    The unconditional rate uses all training targets with four prior
    samples. The level estimate adds eight virtual examples distributed
    at that rate. Conditioning further on the three most recent change
    flags adds eight virtual examples distributed at the level estimate.
    """
    if type(min_rows) is not int or not 1 <= min_rows <= 100_000:
        raise ValueError("EVENTS_MIN_ROWS")
    x, seg, rows, stamp = _arrays(x, segments, ids)
    adjacent = np.flatnonzero(seg[1:] == seg[:-1]) + 1
    models, skipped, profiles = {}, [], []
    for j, channel in enumerate(ids):
        v = x[:, j]
        changes = int((v[adjacent] != v[adjacent-1]).sum())
        same = len(adjacent) - changes
        repeat_fraction = same / len(adjacent) if len(adjacent) else None
        unique = len(np.unique(v))
        profiles.append(dict(channel=channel, unique=unique, repeat_fraction=repeat_fraction,
                             changes=changes, unchanged=same))
        if not 2 <= unique <= 16:
            reason = "LEVEL_COUNT"
        elif min(changes, same) < 20:
            reason = "PAIR_SUPPORT"
        elif repeat_fraction < 0.6:
            reason = "LOW_REPETITION"
        elif len(rows) < min_rows:
            reason = "SHORT_TRAIN"
        else:
            levels, keys, y = _targets(v, rows)
            if y.any() and not y.all():
                models[channel] = _table(levels, keys, y)
                continue
            reason = "SINGLE_CLASS_TRAIN"
        skipped.append(dict(channel=channel, reason=reason))
    return _seal(dict(schema=_FIT, scope="TRAIN_ONLY", input_sha256=stamp, ids=list(ids),
                      channels=list(models), records=len(rows), models=models, skipped=skipped,
                      profiles=profiles, history=_HISTORY, prior_count=_PRIOR, min_rows=min_rows,
                      target="next_recorded_value_changed", min_repeat_fraction=0.6,
                      unique_range=[2, 16], min_pairs_per_outcome=20, labels_used=False))


def select_events(models, x, segments):
    """Validation Brier selects the candidate. Exact ties favor the simpler method."""
    _verify(models, _FIT)
    x, _, rows, stamp = _arrays(x, segments, models["ids"])
    decisions, skipped = {}, []
    for channel in models["channels"]:
        if len(rows) < models["min_rows"]:
            skipped.append(dict(channel=channel, reason="SHORT_VALIDATION"))
            continue
        levels, keys, y = _targets(x[:, models["ids"].index(channel)], rows)
        preds, unseen = _probabilities(models["models"][channel], levels, keys)
        scores = {k: float(np.mean((preds[k]-y)**2)) for k in _NAMES}
        decisions[channel] = dict(selected=min(_NAMES, key=scores.get), brier=scores,
                                  changes=int(y.sum()), unseen_levels=unseen)
    return _seal(dict(schema=_SELECT, scope="VALIDATION_ONLY", input_sha256=stamp,
                      models_sha256=models["artifact_sha256"], metric="brier",
                      records=len(rows), decisions=decisions, skipped=skipped))


def _metrics(y, est, base):
    loss = (est-y)**2
    score, reference = float(loss.mean()), float(np.mean((base-y)**2))
    return dict(records=len(y), changes=int(y.sum()), change_rate=float(y.mean()),
                mean_probability=float(est.mean()), baseline_brier=reference, model_brier=score,
                gain=1-score/reference if reference else None,
                brier_on_changes=float(loss[y].mean()) if y.any() else None,
                brier_on_unchanged=float(loss[~y].mean()) if not y.all() else None)


def score_events(models, decisions, x, segments):
    """Evaluate locked decisions on TEST once. Blocks describe variation, not independent trials."""
    _verify(models, _FIT)
    _verify(decisions, _SELECT)
    if decisions["models_sha256"] != models["artifact_sha256"]:
        raise ValueError("EVENTS_SELECTION_MISMATCH")
    x, _, rows, stamp = _arrays(x, segments, models["ids"])
    results, skipped = [], []
    for channel in models["channels"]:
        if channel not in decisions["decisions"]:
            continue
        decision = decisions["decisions"][channel]
        if len(rows) < models["min_rows"]:
            skipped.append(dict(channel=channel, reason="SHORT_TEST"))
            continue
        levels, keys, y = _targets(x[:, models["ids"].index(channel)], rows)
        preds, unseen = _probabilities(models["models"][channel], levels, keys)
        method = decision["selected"]
        chosen, base = preds[method], preds["base_rate"]
        blocks = [_metrics(y[ix], chosen[ix], base[ix])
                  for ix in np.array_split(np.arange(len(rows)), min(4, len(rows)))]
        results.append(dict(channel=channel, selected=method, reference="base_rate",
                            validation_brier=decision["brier"][method], unseen_levels=unseen,
                            blocks=blocks, **_metrics(y, chosen, base)))
    return _seal(dict(schema="phm.autogen.transition-scores.v1", scope="TEST_ONLY",
                      input_sha256=stamp, selection_sha256=decisions["artifact_sha256"],
                      target=models["target"], metric="brier", results=results, skipped=skipped,
                      block_policy="chronological_equal_target_count", production_approved=False))
