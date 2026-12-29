"""Healthy TRAIN distances and group-level calibration with conservative ties."""
from __future__ import annotations

from bisect import bisect_left
from fractions import Fraction
from math import ceil, isfinite

from .health import fit_reference, score_health
from .telemetry import require


def fit_scorer(healthy_rows, scale_floor, method):
    """Fit once on confirmed healthy TRAIN features; queries never become neighbours."""
    require(method in ("peak_z", "knn"), "CALIBRATION_METHOD")
    reference = fit_reference(healthy_rows, scale_floor)
    if method == "peak_z":
        def peaks(rows):
            return [score_health(reference, row)["peak_z"] for row in rows]
        return peaks

    # Use the same TRAIN reference and engineering floors as the peak score.
    # The third neighbour limits the influence of an isolated close value.
    from sklearn.neighbors import KDTree

    channels = sorted(reference["center"])

    def vectors(rows):
        result = []
        for row in rows:
            residual = score_health(reference, row)["channel_z"]
            result.append([residual[c] for c in channels])
        return result

    tree = KDTree(vectors(healthy_rows), metric="euclidean")

    def distances(rows):
        if not rows:
            return []
        values, _ = tree.query(vectors(rows), k=3)
        return values[:, -1].tolist()
    return distances


def _valid(x):
    return type(x) in (float, int) and 0 <= x <= 1e24 and isfinite(x)


def fit_cutoff(scores, alpha=0.1):
    """One value per calibration unit. With too few units there is no finite cutoff."""
    require(type(alpha) in (int, float) and 0 < alpha <= 0.2, "CALIBRATION_ALPHA")
    require(isinstance(scores, (tuple, list)) and all(map(_valid, scores)),
            "CALIBRATION_SCORES")
    ordered = sorted(scores)
    n = len(ordered)
    rank = ceil((n + 1) * (1 - Fraction(str(alpha))))
    return {"status": "READY" if rank <= n else "ABSTAIN", "n": n, "rank": rank,
            "alpha": alpha, "threshold": ordered[rank-1] if rank <= n else None,
            "sorted_scores": ordered}


def assess(cutoff, score):
    """Compare against a fitted cutoff. Larger deviations have smaller tail ranks."""
    require(_valid(score), "CALIBRATION_SCORE")
    result = {"status": cutoff["status"], "score": score, "n": cutoff["n"],
              "threshold": cutoff["threshold"], "p_value": None,
              "alarm": None, "watch": None, "clear": None}
    if cutoff["status"] == "READY":
        n = cutoff["n"]
        p = Fraction(1 + n - bisect_left(cutoff["sorted_scores"], score), n + 1)
        alpha = Fraction(str(cutoff["alpha"]))
        result.update(p_value=float(p), alarm=score > cutoff["threshold"],
                      watch=p <= 2 * alpha, clear=p > 3 * alpha)
    return result
