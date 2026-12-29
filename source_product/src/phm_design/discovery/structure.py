"""Numerical evidence on one supplied slice of an unlabeled, segmented series.

No interpolation, labels, inferred calendar, or diagnostic states. The caller
must slice *before* describing training data. Changes, lags, plateaus and
32-record blocks never cross time breaks. Whole-span harmonic fits use only
observed relative times, so they inherit any ambiguity in clock unwrapping.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np


_LAGS = (1, 2, 4, 8, 16, 32, 64, 128)
_BLOCK = 32
_MAX_SHIFT = 8
_SCAN_LIMIT = 4096


def _center(x):
    # Subtracting a local anchor keeps constant offset sensors exactly constant.
    y = x - x[:1]
    return y - y.mean(axis=0)


def _scale(x):
    centered = _center(x)
    sd = np.sqrt((centered * centered).mean(axis=0))
    return np.divide(centered, sd, out=np.zeros_like(centered), where=sd > 0), sd


def _corr(a, b=None):
    """Pearson r. Constant or undersupported columns are unknown, including on the diagonal."""
    if len(a) < 3:
        return [[None] * a.shape[1] for _ in range(a.shape[1])]
    x, sx = _scale(a)
    y, sy = (x, sx) if b is None else _scale(b)
    matrix = np.clip(x.T @ y / len(x), -1, 1).tolist()
    for i, j in np.argwhere((sx[:, None] == 0) | (sy[None, :] == 0)):
        matrix[i][j] = None
    return matrix


def _grid(levels):
    """Observed spacing only. Reject irregular ladders instead of reporting ADC resolution."""
    if len(levels) < 2:
        return None
    gaps = np.diff(levels)
    near = float(gaps.min())
    step = float(np.median(gaps[gaps <= 1.001 * near]))
    if step <= 0 or gaps.max() > 16.001 * step:
        return None
    lattice = gaps / step
    if lattice.max() > 16 or np.max(np.abs(lattice - np.rint(lattice))) > 1e-3:
        return None
    return step


def _summary(t, x, s, name, group):
    levels = np.unique(x)
    delta = np.diff(x)
    valid = s[:-1] == s[1:]
    d = delta[valid]
    times = t - t.mean()
    breaks = np.flatnonzero((delta != 0) | ~valid) + 1
    longest = int(np.diff(np.r_[0, breaks, len(x)]).max())
    changed = int(np.count_nonzero(d))
    p05, middle, p95 = np.quantile(x, [0.05, 0.5, 0.95])
    n = len(x) // 2
    return dict(id=name, group=group, min=float(levels[0]), max=float(levels[-1]),
                mean=float(x.mean()), std=float((x - x[0]).std()), median=float(middle),
                mad=float(np.median(abs(x - middle))), p05=float(p05), p95=float(p95),
                unique=len(levels), step=_grid(levels), adjacent_pairs=len(d), transitions=changed,
                repeat_fraction=(len(d)-changed) / len(d) if len(d) else None,
                transition_fraction=changed / len(d) if len(d) else None,
                longest_plateau=longest, increment_std=float((d - d[0]).std()) if len(d) else None,
                mean_shift=float((x[-n:] - x[:n]).mean()),
                slope_per_hour=float(3600 * np.dot(times, x-x[0]) / np.dot(times, times)),
                lags=[])


def _lag_tables(t, x, s, channels):
    diff = np.diff(x, axis=0)
    for k in _LAGS:
        if k >= len(s):
            break
        good = s[:-k] == s[k:]
        a, b = x[:-k][good], x[k:][good]
        level = _corr(a, b)
        dg = s[:-(k+1)] == s[k+1:]
        change = _corr(diff[:-k][dg], diff[k:][dg])
        seconds = float(np.median((t[k:]-t[:-k])[good])) if len(a) else None
        mae = np.abs(a-b).mean(axis=0).tolist() if len(a) else [None]*len(channels)
        for i, channel in enumerate(channels):
            channel["lags"].append(dict(lag=k, median_seconds=seconds, pairs=len(a),
                                        level_r=level[i][i], mae=mae[i],
                                        difference_pairs=int(dg.sum()), difference_r=change[i][i]))


def _shifts(x, s):
    """Positive k compares increments of the left column with later right increments."""
    d = np.diff(x, axis=0)
    result = {}
    for k in range(_MAX_SHIFT + 1):
        good = s[:-(k+1)] == s[k+1:]
        a, b = d[:len(good)][good], d[k:][good]
        mat = _corr(a, b)
        result[k] = (mat, len(a))
        if k:
            result[-k] = (list(zip(*mat)), len(a))
    return result


def _control_lags(x, s, names):
    n = len(x) // 2
    full = _shifts(x, s)
    first, second = _shifts(x[:n], s[:n]), _shifts(x[n:], s[n:])
    result = []
    for i, j in combinations(range(len(names)), 2):
        eligible = {k: mat[i][j] for k, (mat, count) in full.items()
                    if count >= 16 and mat[i][j] is not None}
        if not eligible:
            continue
        k = max(eligible, key=lambda u: (abs(eligible[u]), -abs(u)))
        result.append(dict(left=names[i], right=names[j], lag=k, pairs=full[k][1],
                           r=eligible[k], zero_r=full[0][0][i][j],
                           early_r=first[k][0][i][j], late_r=second[k][0][i][j]))
    return result


def _blocks(x, s):
    # Equal-length nonoverlapping blocks. Discard incomplete remainders in this comparison only.
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1, len(s)]
    idx = [i for a, b in zip(starts, starts[1:]) for i in range(a, b-_BLOCK+1, _BLOCK)]
    if not idx:
        return x[:0], x[:0]
    blocks = x[np.asarray(idx)[:, None] + np.arange(_BLOCK)]
    offset = blocks - blocks[:, :1]
    avg = offset.mean(axis=1)
    return avg + blocks[:, 0], (offset - avg[:, None]).reshape(-1, x.shape[1])


def _principal(x, ids, group):
    z, sd = _scale(x)
    used = int(np.count_nonzero(sd))
    if used < 2:
        return (dict(group=group, channels=ids, active=used, common_fraction=None,
                     loadings=None, residual_std=None), np.zeros(len(z)))
    e, v = np.linalg.eigh(z.T @ z / len(z))
    weights = v[:, -1]
    if weights[np.argmax(np.abs(weights))] < 0:
        weights = -weights
    score = z @ weights
    residuals = (z - score[:, None] * weights) * sd
    return (dict(group=group, channels=ids, active=used, common_fraction=min(1., float(e[-1]/used)),
                 loadings=weights.tolist(), residual_std=residuals.std(axis=0).tolist()), score)


def _spectrum(t, x, s, controls=False):
    """Shared floating-trend sinusoidal least squares on actual observation times.

    Each score is the fraction of linearly detrended energy explained by adding
    sin and cos. We center and project both regressors and response off the
    linear trend. Five sign-flipped block controls preserve short runs, not
    long phase coherence. These are stress controls, not significance tests.
    """
    if len(t) < 32:
        return None
    span = float(t[-1] - t[0])
    top = min(64, len(t)//5, span / (5 * float(np.median(np.diff(t)))))
    grid = np.arange(1.5 if not controls else 2., top+1e-8, 0.125)
    if not len(grid):
        return None
    # Bound the frequency scan independently of the record length. Preserve
    # actual times at all selected points and use no interpolated readings.
    rng = np.random.default_rng(9)
    n = min(len(t), _SCAN_LIMIT)
    edges = np.linspace(0, len(t), n+1, dtype=int)
    idx = rng.integers(edges[:-1], edges[1:])
    u = (t[idx]-t[0])/span
    trend = np.column_stack([np.ones(n), u-u.mean()])
    trend /= np.sqrt((trend**2).sum(axis=0))

    def detrend(a):
        return a - trend @ (trend.T @ a)

    a, _ = _scale(x[idx])
    d = detrend(a)
    q = [d]
    if controls:
        block = max(4, len(t)//32)
        boundaries = np.flatnonzero((np.arange(1, len(t)) % block == 0) | (np.diff(s) != 0)) + 1
        keys = np.searchsorted(boundaries, idx, side="right")
        for _ in range(5):
            sign = rng.choice([-1, 1], size=len(boundaries)+1)
            q.append(detrend(d * sign[keys, None]))
    response = np.column_stack(q)
    norm = np.linalg.norm(response, axis=0)
    response /= np.where(norm > 1e-10, norm, 1)
    response[:, norm <= 1e-10] = 0.
    powers = []
    for lo in range(0, len(grid), 64):
        angles = (2*np.pi*u[:, None])*grid[None, lo:lo+64]
        cosine = detrend(np.cos(angles))
        sine = detrend(np.sin(angles))
        cc = (cosine*cosine).sum(axis=0)[:, None]
        ss = (sine*sine).sum(axis=0)[:, None]
        cs = (sine*cosine).sum(axis=0)[:, None]
        det = cc*ss-cs*cs
        yc, ys = cosine.T @ response, sine.T @ response
        exp = ss*yc**2+cc*ys**2-2*cs*yc*ys
        powers.append(np.divide(exp, det, out=np.zeros_like(exp), where=det > 1e-10*n*n))
    power = np.clip(np.vstack(powers), 0, 1)
    peaks = np.argmax(power[:, :x.shape[1]], axis=0)
    return span/grid[peaks], power.max(axis=0).reshape(-1, x.shape[1])


def _periods(t, x, s):
    n = len(t)//2
    rows = []
    main = _spectrum(t, x, s, controls=True)
    if main is None:
        return [None]*x.shape[1]
    early = _spectrum(t[:n], x[:n], s[:n])
    late = _spectrum(t[n:], x[n:], s[n:])
    period, powers = main
    for i, sec in enumerate(period):
        power = float(powers[0, i])
        if power == 0:
            rows.append(None)
            continue
        control = float(powers[1:, i].max())
        cycles = round(float((t[-1]-t[0]) / sec), 6)
        halves, strengths = [], []
        for part in (early, late):
            strength = 0 if part is None else float(part[1][0, i])
            halves.append(float(part[0][i]) if strength else None)
            strengths.append(strength)
        repeat = (cycles >= 4 and power >= 0.2 and power > control and min(strengths) >= 0.1
                  and all(abs(v/sec - 1.) <= 0.15 for v in halves))
        rows.append(dict(period_s=float(sec), cycles=cycles, power=power, control_power=control,
                         early_period_s=halves[0], late_period_s=halves[1],
                         early_power=strengths[0], late_power=strengths[1], replicated=bool(repeat)))
    return rows


def describe(elapsed, values, segments, sources, *, scope="TRAIN_ONLY"):
    """Describe only the supplied prefix or a separately marked retrospective slice."""
    t = np.asarray(elapsed, dtype=np.float64)
    x = np.asarray(values, dtype=np.float64)
    s = np.asarray(segments)
    if scope not in ("TRAIN_ONLY", "FULL_DESCRIPTIVE"):
        raise ValueError("STRUCTURE_SCOPE")
    if (t.ndim != 1 or not 2 <= len(t) <= 100000 or x.ndim != 2 or len(x) != len(t)
            or not 1 <= x.shape[1] <= 16 or s.shape != t.shape or s.dtype.kind not in "iu"
            or not np.isfinite(t).all() or not np.isfinite(x).all()
            or np.max(np.abs(x)) > 1e12 or np.max(np.abs(t)) > 1e14
            or np.any(np.diff(t) < 1e-12) or np.any(s[1:] < s[:-1])):
        raise ValueError("STRUCTURE_INPUT")
    if (not isinstance(sources, (list, tuple)) or not sources or
            not all(isinstance(src, dict) and type(src.get("group")) is str and src["group"]
                    and isinstance(src.get("channels"), (list, tuple)) and src["channels"]
                    and all(type(k) is str and k for k in src["channels"]) for src in sources)):
        raise ValueError("STRUCTURE_SOURCES")
    names = [k for src in sources for k in src["channels"]]
    if len(set(names)) != len(names) or len(names) != x.shape[1]:
        raise ValueError("STRUCTURE_CHANNELS")
    groups, scores, channels = [], [], []
    idx = {}
    for src in sources:
        group = src["group"]
        for channel in src["channels"]:
            col = len(channels)
            idx.setdefault(group, []).append(col)
            channels.append(_summary(t, x[:, col], s, channel, group))
    for group, cols in idx.items():
        stats, score = _principal(x[:, cols], [names[i] for i in cols], group)
        groups.append(stats)
        scores.append(score)
    _lag_tables(t, x, s, channels)
    for row, period in zip(channels+groups, _periods(t, np.column_stack([x, *scores]), s), strict=True):
        row["periodicity"] = period
    slow, fast = _blocks(x, s)
    diff = np.diff(x, axis=0)[s[1:] == s[:-1]]
    return dict(schema="phm.autogen.structure.v1", scope=scope, records=len(t), channels=channels,
                groups=groups, level_correlation=_corr(x), difference_correlation=_corr(diff),
                slow_correlation=_corr(slow), fast_correlation=_corr(fast), block_count=len(slow),
                block_samples=_BLOCK, lag_controls=_control_lags(x, s, names),
                adjacent_pairs=len(diff), labels_used=False, diagnostic_utility="UNKNOWN",
                interpretation=[
                    "step 仅概括近似均匀的观测数值间距，不能确定仪器分辨率。重复按导出值完全相同计。",
                    "差分及滞后不跨分段。完整 32 点块取均值与块内去均值，尾部不足整块仅在此项舍弃。",
                    "组内非恒定通道标准化后求首主成分及原量纲残差。共同变化不能说明因果或共同故障。",
                    "lag_controls 在差分 ±8 步内选择绝对相关较高且至少有 16 对的滞后，正值指左列在先。两半仅作描述。",
                    "按相对时钟去线性趋势并拟合正弦余弦，最多分层取 4096 点。主扫描从 2 个周期起，每次增加 0.125 个周期，上限取决于记录数与采样间隔，至多 64 个周期。",
                    "至少覆盖 4 个周期、能量解释率 ≥0.2 且超过五次分块变号对照的最大值、两半各 ≥0.1 且周期偏差均 ≤15% 才记为复现。",
                    "周期拟合假定相对时钟可跨段比较。结果是有限范围的候选，不是显著性检验或日历节律证明。",
                ])
