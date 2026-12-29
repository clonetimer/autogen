"""Independent constructed cycles only. No study holdouts are generated here."""
from hashlib import sha256
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from phm_design.io import digest
from phm_design.mechanism_calibration import calibrate, fit_reference, tail_means


def _group(offset, size=8):
    x = np.zeros((size + 1, 16, 5), np.float32)
    x[..., 0] = x[..., 3] = 42
    x[..., 1] = 40
    x[..., 2] = 77  # Intentionally large inactive values must have no effect.
    y = np.zeros(len(x), dtype=np.int64)
    y[1] = 1
    for i, row in enumerate(x):
        start = i % 3
        end = start + 10 + i % 4
        row[start:end, 4] = 1
        zero = 1 + i * .125
        row[start:start + 4, 2] = 2 + zero + np.array([-.5, .25, 0, .25])
        row[start + 4:end, 2] = 2 + zero + offset + i * .25
    return x, y


def _groups():
    return {"alpha": _group(-1.), "beta": _group(.5, size=10)}


def test_tail_means_match_healthy_fit_and_exclude_inactive_and_prefix_points():
    groups = _groups()
    ref = fit_reference(groups)
    for name, (x, y) in groups.items():
        out = tail_means(torch.from_numpy(x))
        assert out.shape == (len(x),) and out.dtype == torch.float64
        expected = [r["tail_mean_k"] for r in ref["devices"][name]]
        np.testing.assert_allclose(out.numpy()[y == 0], expected)
        assert out[1].item() == pytest.approx((-1. if name == "alpha" else .5) + .25)


def test_healthy_only_reference_reproduces_cycle_and_point_statistics():
    groups = _groups()
    ref = fit_reference(groups)
    assert json.loads(json.dumps(ref, allow_nan=False)) == ref
    assert ref["healthy_cycles"] == 18
    all_tail, all_means = [], []
    for name, (x, y) in groups.items():
        records = ref["devices"][name]
        assert [r["cycle_index"] for r in records] == np.flatnonzero(y == 0).tolist()
        for rec in records:
            row = x[rec["cycle_index"]]
            assert rec["sha256"] == sha256(row.astype("<f4").tobytes()).hexdigest()
            on = row[row[:, 4] == 1].astype(np.float64)
            r = on[:, 2] - (on[:, 0] - on[:, 1])
            tail = r[4:] - r[:4].mean()
            assert rec["tail_mean_k"] == pytest.approx(tail.mean())
            all_tail.extend(tail)
            all_means.append(tail.mean())
    assert ref["median_k"] == pytest.approx(np.median(all_means))
    np.testing.assert_allclose(ref["reference_interval_95_k"], np.quantile(all_means, [.025, .975]))
    expected = 1.4826 * np.median(np.abs(np.array(all_tail) - np.median(all_tail)))
    assert ref["scale_k"] == pytest.approx(expected)
    for x, y in groups.values():
        x[y == 1, :, 2] = 999
    assert fit_reference(dict(reversed(list(groups.items())))) == ref


def test_bootstrap_keeps_whole_devices_and_does_not_touch_global_rng():
    groups = _groups()
    groups["gamma"] = _group(4.)
    before = torch.get_rng_state()
    ref = fit_reference(groups)
    assert torch.equal(before, torch.get_rng_state())
    assert ref["bootstrap"] == dict(seed=5107, draws=2000, unit="device", descriptive=True)
    rng = np.random.default_rng(5107)
    means = [[r["tail_mean_k"] for r in rows] for rows in ref["devices"].values()]
    draws = [np.median([v for idx in batch for v in means[idx]])
             for batch in rng.integers(3, size=(2000, 3))]
    np.testing.assert_allclose(ref["median_ci_95_k"], np.quantile(draws, [.025, .975]))


def test_single_window_calibration_preserves_inactive_and_other_channels():
    ref = fit_reference(_groups())
    x = torch.from_numpy(_group(2.)[0]).requires_grad_()
    original = x.detach().clone()
    out = calibrate(x, ref)
    assert out.dtype == x.dtype and out.shape == x.shape
    assert torch.equal(x, original)
    assert torch.equal(out[..., [0, 1, 3, 4]], x[..., [0, 1, 3, 4]])
    assert torch.equal(out[x[..., 4] == 0], x[x[..., 4] == 0])
    for i, cycle in enumerate(x):
        on = cycle[:, 4] == 1
        r = cycle[on, 2] - 2
        expected = 2 + (r - r[:4].mean() - ref["median_k"]) / ref["scale_k"]
        torch.testing.assert_close(out[i, on, 2], expected)
        assert torch.equal(calibrate(cycle[None], ref)[0], out[i])
    # A per-device constant sensor offset cancels. A later step still propagates.
    shifted = original.clone()
    shifted[..., 2] += 7 * shifted[..., 4]
    torch.testing.assert_close(calibrate(shifted, ref), out)
    shifted[0, 7, 2] += .5
    assert (calibrate(shifted, ref) - out)[0, 7, 2].item() == pytest.approx(.5 / ref["scale_k"])
    out[0, 7, 2].backward()
    assert x.grad[0, 7, 2].item() == pytest.approx(1 / ref["scale_k"])
    assert torch.count_nonzero(x.grad[1:]) == 0


def test_floor_keeps_constant_health_reference_finite():
    groups = _groups()
    for x, y in groups.values():
        x[y == 0, :, 2] = 3
    ref = fit_reference(groups)
    assert ref["scale_k"] == .05
    assert ref["median_ci_95_k"] == ref["reference_interval_95_k"] == [0., 0.]


@pytest.mark.parametrize("problem", ["short", "long", "fragment", "nonbinary", "nan"])
def test_invalid_waveforms_fail_on_fit_and_apply(problem):
    groups = _groups()
    ref = fit_reference(groups)
    x = groups["alpha"][0]
    if problem == "short":
        x[0, 9, 4] = 0
    elif problem == "long":
        x[0, :14, 4] = 1
    elif problem == "fragment":
        x[0, 4, 4] = 0
        x[0, 10, 4] = 1
    elif problem == "nonbinary":
        x[0, 3, 4] = .5
    else:
        x[0, 4, 0] = np.nan
    with pytest.raises(ValueError):
        fit_reference(groups)
    with pytest.raises(ValueError):
        calibrate(torch.from_numpy(x), ref)


def test_device_count_health_count_shape_and_binary_labels_are_required():
    groups = _groups()
    x, y = groups["alpha"]
    for bad in [{}, {"a": (x, y)}, {**groups, "b": _group(0., size=7)},
                {**groups, "b": (x, y[:-1])}, {**groups, "b": (x, y + 1)},
                {**groups, "b": (x[..., :4], y)}, {**groups, "b": (x.astype(float), y)}]:
        with pytest.raises(ValueError):
            fit_reference(bad)
    ref = fit_reference(groups)
    for bad in [x[..., :4], x.astype(float), x[:0], x[:, :14]]:
        with pytest.raises(ValueError):
            calibrate(torch.from_numpy(bad), ref)


def test_reference_integrity_and_scale_checks():
    ref = fit_reference(_groups())
    x = torch.from_numpy(_group(0.)[0])
    ref["median_k"] += .1
    with pytest.raises(ValueError, match="REFERENCE"):
        calibrate(x, ref)
    ref.pop("reference_sha256")
    ref["scale_k"] = 0
    with pytest.raises(ValueError, match="REFERENCE"):
        calibrate(x, {**ref, "reference_sha256": digest(ref)})
