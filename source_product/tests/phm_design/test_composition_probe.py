"""Matched controls, order counterfactual and release evidence for the offline probe."""
from collections import Counter
from copy import deepcopy
import json

import pytest

from scripts import probe_composition as probe


def _triples(window, dilation):
    """Causal width-three convolutional input multiset, including left padding."""
    padded = [0.0] * (2 * dilation) + [point[0] for point in window]
    return Counter((padded[i], padded[i+dilation], padded[i+2*dilation])
                   for i in range(len(window)))


@pytest.mark.parametrize("devices,role", [(probe._TRAIN, "TRAIN"), (probe._HELD, "VALIDATION")])
def test_pair_statistics_and_matched_control_collide_by_construction(devices, role):
    rows, values = probe._batch(devices, role)
    assert len(set(r["source_sha256"] for r in rows)) == len(rows) == 24
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["physical_id"] == b["physical_id"] and a["label"] != b["label"]
        x, y = values[a["record_id"]], values[b["record_id"]]
        assert len(x) == len(y) == 32 and x[0] == y[0] and x[-1] == y[-1]
        assert sorted(x) == sorted(y)
        assert probe._swap(x) == y and probe._swap(y) == x
        assert _triples(x, 4) == _triples(y, 4)
        assert _triples(x, 1) != _triples(y, 1)


def test_only_dilation_changes_and_paired_initialization_is_identical():
    torch = pytest.importorskip("torch")
    from phm_design.composition.compiler import build

    cards = probe._cards(probe.SEEDS[0])
    components = {i["id"]: i for i in cards["components"]["items"]}
    control = deepcopy(components["phase_aligned"])
    control["id"] = "conv"
    control["nodes"][0]["args"]["dilation"] = 1
    assert control == components["conv"]
    with torch.random.fork_rng(devices=[]):
        weights = []
        for name in ("local", "matched"):
            torch.random.default_generator.manual_seed(probe.SEEDS[0])
            weights.append(build(cards, probe._graphs()[name]).state_dict())
        assert weights[0].keys() == weights[1].keys()
        assert all(torch.equal(tensor, weights[1][k]) for k, tensor in weights[0].items())


def test_cli_fits_before_opening_holdout_then_reports_every_graph(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from phm_design.composition import learning

    original_fit, original_batch = learning.fit, probe._batch
    events = []

    def tracking_fit(cards, spec, train, values):
        assert {r["role"] for r in train} == {"TRAIN"}
        assert {r["physical_id"] for r in train} == set(dict(probe._TRAIN))
        assert set(values) == {r["record_id"] for r in train}
        events.append("fit")
        return original_fit(cards, spec, train, values)

    def tracking_batch(devices, role):
        events.append(role)
        return original_batch(devices, role)

    monkeypatch.setattr(learning, "fit", tracking_fit)
    monkeypatch.setattr(probe, "_batch", tracking_batch)
    initial_rng, threads = torch.get_rng_state(), torch.get_num_threads()
    out = tmp_path / "reports" / "probe.json"
    probe.main(["--output", str(out)])
    assert torch.equal(initial_rng, torch.get_rng_state())
    assert torch.get_num_threads() == threads
    assert events == ["TRAIN"] + ["fit"] * 15 + ["VALIDATION"]
    raw = out.read_bytes()
    report = json.loads(raw)
    assert report["actual_fit_calls"] == 15
    assert not report["selected_on_holdout"] and not report["production_approved"]
    train, held = report["train"], report["held"]
    assert set(train["devices"]).isdisjoint(held["devices"])
    cases = report["cases"]
    assert set(cases) == {"mean", "statistics", "matched", "local", "parallel"}
    assert len({r["train_sha256"] for case in cases.values() for r in case["runs"]}) == 1
    for case in cases.values():
        assert [run["seed"] for run in case["runs"]] == list(probe.SEEDS)
        for run in case["runs"]:
            for key in ("intact", "swapped_vs_original_labels"):
                groups = run[key]["devices"]
                assert {g["physical_id"] for g in groups} == set(held["devices"])
                assert all(g["tp"] + g["tn"] + g["fp"] + g["fn"] == 8 for g in groups)
            assert (run["intact"]["macro_balanced_accuracy"]
                    + run["swapped_vs_original_labels"]["macro_balanced_accuracy"]) == pytest.approx(1)
    for key in ("parameters", "macs"):
        assert cases["local"][key] == cases["matched"][key]
    assert cases["mean"]["balanced_accuracy"]["mean"] == 0.5
    assert cases["local"]["balanced_accuracy"]["mean"] > cases["matched"]["balanced_accuracy"]["mean"]
    assert cases["local"]["swapped_vs_original_balanced_accuracy"]["mean"] < 0.5
    with pytest.raises(SystemExit):
        probe.main(["--output", str(out)])
    assert out.read_bytes() == raw and events.count("fit") == 15
