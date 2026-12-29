"""Audit supervised and unlabeled device isolation and actual adaptation costs."""
from copy import deepcopy
import json

import pytest

torch = pytest.importorskip("torch")

from phm_design.industrial import adaptation, neural_transfer
from phm_design.industrial.networks import structures
from phm_design.industrial.neural_fit import fit_network, predict_network
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.contracts import _fingerprint


TRIAL = {
    "equipment_id": "pump", "task_type": "classification",
    "validation_target": "unseen_physical_device", "input_channels": ["acc"],
    "labels": ["F", "H"], "healthy_label": "H", "candidate_families": ["cnn1d", "linear"],
    "budget": {"seed": 42, "max_trials": 3, "max_memory_mb": 128, "max_fit_seconds": 120},
}
CONFIG = {"widths": [4], "kernels": [3], "steps": 5, "transfer_steps": 2,
          "max_candidates": 3, "max_parameters": 4096, "learning_rate": 0.04}


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _batch(n=3, samples=8, family="cnn1d"):
    rows, values = [], {}
    aux, extra = [], {}
    for i in range(n + 1):
        for j in range(2):
            key = f"L{i}_{j}"
            rows.append({"record_id": key, "role": "TRAIN", "physical_id": f"d{i}",
                         "environment_id": "rated" if i == 0 else "new",
                         "label": "F" if j else "H"})
            values[key] = [[(1 if i == 0 else 0.6) * (-1) ** (t // (1 + j)) + i * .01]
                           for t in range(samples)]
            if i:
                rid = f"U{i}_{j}"
                aux.append({"record_id": rid, "physical_id": f"d{i}", "environment_id": "new",
                            "session_id": f"s{i}", "source_sha256": _fingerprint(rid),
                            "start_utc": f"2026-01-01T00:00:0{j}Z",
                            "end_utc": f"2026-01-01T00:00:0{j + 1}Z"})
                extra[rid] = [[v[0] * 1.1] for v in values[key]]
    devices = sorted({r["physical_id"] for r in aux})
    receipt = {
        "schema": "phm.autogen.unlabeled-intake.v1", "environment_id": "new",
        "devices": devices, "device_counts": {d: 2 for d in devices}, "windows": len(aux),
        "manifest_sha256": _fingerprint({"schema": "phm.autogen.unlabeled.v1",
                                          "equipment_id": "pump", "records": aux}),
        "wave_sha256": {k: _fingerprint(v) for k, v in extra.items()},
    }
    spec = structures(1, samples, families=[family], widths=[4], kernels=[3],
                      max_parameters=4096, max_candidates=1)[0]
    source = fit_network(spec, list(values.values())[:2], [0, 1], seed=42, steps=5,
                         learning_rate=0.04)
    return {"rows": rows, "values": values, "trial": deepcopy(TRIAL), "config": dict(CONFIG),
            "parent": source, "new_devices": devices, "unlabeled": (aux, extra, receipt)}


def test_ten_way_comparison_replay_provenance_cost_and_no_mutation():
    inputs = _batch()
    snapshot = deepcopy(inputs)
    selected, study, controls = result = adaptation.adapt_network(**inputs)
    assert inputs == snapshot
    assert selected == controls[study["selected_strategy"]]
    assert selected["artifact_sha256"] == study["selected_artifact_sha256"]
    assert study["unlabeled"] == inputs["unlabeled"][2]
    assert study["actual_fit_calls"] == 44 and study["hard_fit_limit"] == 64
    assert study["fit_breakdown"] == {"alignment": 4, "pretraining": 8, "supervised": 32}
    assert set(controls) == set(adaptation.STRATEGIES) and len(controls) == 10
    assert controls["aligned"]["weight_sha256"] == inputs["parent"]["weight_sha256"]
    assert controls["aligned"]["center"] != inputs["parent"]["center"]
    assert controls["aligned_frozen"]["scale"] == controls["aligned"]["scale"]
    assert controls["aligned_ssl"]["scale"] == controls["aligned"]["scale"]
    assert controls["ssl_frozen"]["scale"] == inputs["parent"]["scale"]
    index = {c["strategy"]: c for c in study["candidates"]}
    assert index["source_only"]["trainable_parameters"] == index["aligned"]["steps"] == 0
    assert index["scratch_long"]["steps"] == 2 * CONFIG["transfer_steps"]
    assert index["scratch_long"]["pretraining_steps"] == 0
    assert index["aligned_frozen"]["trainable_parameters"] == index["frozen"]["trainable_parameters"]
    for name, start in [("ssl_frozen", "source_only"), ("aligned_ssl", "aligned")]:
        pre = study["pretraining"][name]
        assert pre["parent_artifact_sha256"] == controls[start]["artifact_sha256"]
        assert controls[name]["encoder_sha256"] == pre["encoder_sha256"]
        assert pre["encoder_sha256"] != inputs["parent"]["encoder_sha256"]
        assert pre["learning_rate"] == .003
        assert index[name]["steps"] == index["scratch_long"]["steps"]
        assert index[name]["pretraining_parameters"] == pre["trainable_parameters"]
        assert index[name]["pretraining_steps"] == index[name]["supervised_steps"] == 2
    for name, artifact in controls.items():
        assert artifact["artifact_sha256"] == index[name]["artifact_sha256"]
        assert len(predict_network(artifact, list(inputs["values"].values()))) == 8
    assert study["selection_sha256"] == _fingerprint(
        {k: v for k, v in study.items() if k != "selection_sha256"})
    json.dumps(result, allow_nan=False)
    assert result == adaptation.adapt_network(**inputs)


def test_held_device_absent_from_scaler_encoder_and_all_supervised_fits(monkeypatch):
    inputs = _batch()
    aux, extra, _ = inputs["unlabeled"]
    indices = {_fingerprint(data[row["record_id"]]): row["physical_id"]
               for rows, data in [(inputs["rows"], inputs["values"]), (aux, extra)]
               for row in rows}
    trace = []

    def track(name, function, pos):
        def wrapped(*args, **kwargs):
            trace.append((name, {indices[_fingerprint(x)] for x in args[pos]}))
            return function(*args, **kwargs)
        return wrapped

    monkeypatch.setattr(adaptation, "pretrain_encoder", track("ssl", adaptation.pretrain_encoder, 1))
    monkeypatch.setattr(adaptation, "align_channels", track("align", adaptation.align_channels, 1))
    for module in (neural_transfer, adaptation):
        monkeypatch.setattr(module, "timed_fit", track("head", module.timed_fit, 1))
    _, study, _ = adaptation.adapt_network(**inputs)
    assert len(trace) == study["actual_fit_calls"]
    for i, held in enumerate(["d1", "d2", "d3", None]):
        allowed = set(inputs["new_devices"]) - {held}
        chunk = trace[i * 11:(i + 1) * 11]
        assert chunk.count(("ssl", allowed)) == 2
        assert chunk.count(("align", allowed)) == 1
        assert chunk.count(("head", allowed)) == 7
        assert chunk.count(("head", allowed | {"d0"})) == 1
        if held:
            for candidate in study["candidates"]:
                audit = candidate["folds"][i]
                assert audit["physical_id"] == held
                if candidate["strategy"] in {"ssl_frozen", "aligned_ssl", "aligned", "aligned_frozen"}:
                    assert set(audit["aux_devices"]) == allowed
                    assert audit["aux_windows"] == 4 and len(audit["aux_sha256"]) == 64
                else:
                    assert not audit["aux_devices"] and not audit["aux_windows"]


def test_single_target_uses_preset_alignment_without_inventing_fold_scores(monkeypatch):
    monkeypatch.setattr(adaptation, "predict_network", lambda *a: pytest.fail("unexpected evaluation"))
    selected, study, controls = adaptation.adapt_network(**_batch(n=1))
    assert study["selection_method"] == "PRESET_SINGLE_DEVICE_NO_RANKING"
    assert study["selected_strategy"] == "aligned" and selected == controls["aligned"]
    assert study["actual_fit_calls"] == 11
    assert all(not c["folds"] and c["worst_endpoint"] is c["macro_balanced_accuracy"] is None
               for c in study["candidates"])


def test_ties_retain_the_original_weights_and_scaler(monkeypatch):
    monkeypatch.setattr(adaptation, "predict_network", lambda *a: [0, 1])
    inputs = _batch(2)
    selected, study, _ = adaptation.adapt_network(**inputs)
    assert study["selected_strategy"] == "source_only" and selected == inputs["parent"]


@pytest.mark.parametrize("case", [
    "linear", "short", "many", "wrong_group", "missing_label", "role", "step_limit",
    "mixed", "dropped", "tamper", "foreign", "count", "manifest", "duplicate", "encoder",
])
def test_incompatible_input_rejected_before_any_training(case, monkeypatch):
    inputs = _batch(5 if case == "many" else 2, samples=3 if case == "short" else 8,
                    family="linear" if case == "linear" else "cnn1d")
    rows, extra, receipt = inputs["unlabeled"]
    if case == "wrong_group":
        inputs["new_devices"].pop()
    elif case == "missing_label":
        inputs["rows"][-1]["label"] = "H"
    elif case == "role":
        rows[1]["role"] = "VALIDATION"
    elif case == "step_limit":
        inputs["config"]["transfer_steps"] = 501
    elif case == "mixed":
        inputs["rows"][-1]["environment_id"] = "rated"
    elif case == "dropped":
        del extra[rows[1]["record_id"]]
    elif case == "tamper":
        extra["U1_1"][0][0] += .02
    elif case == "foreign":
        rows[1]["physical_id"] = "d0"
    elif case == "count":
        receipt["device_counts"]["d1"] = 4
    elif case == "manifest":
        receipt["manifest_sha256"] = "a" * 64
    elif case == "duplicate":
        extra["U1_1"] = inputs["values"]["L1_0"]
        receipt["wave_sha256"]["U1_1"] = _fingerprint(extra["U1_1"])
    elif case == "encoder":
        inputs["parent"]["encoder_sha256"] = "0" * 64
    monkeypatch.setattr(adaptation, "_fit_split", lambda *a: pytest.fail("unexpected training"))
    with pytest.raises(ContractRejected):
        adaptation.adapt_network(**inputs)


@pytest.mark.parametrize("best", ["aligned_ssl", "scratch"])
def test_unique_winner_can_be_pretrained_or_cold_started(monkeypatch, best):
    original = adaptation._fit_split
    best_in_fold = None

    def track(*args):
        nonlocal best_in_fold
        result = original(*args)
        best_in_fold = result[0][best]
        return result

    monkeypatch.setattr(adaptation, "_fit_split", track)
    monkeypatch.setattr(adaptation, "predict_network",
                        lambda model, _: [0, 1] if model is best_in_fold else [1, 0])
    selected, study, models = adaptation.adapt_network(**_batch(2))
    assert study["selected_strategy"] == best and selected == models[best]
    assert selected["class_counts"] == [2, 2]
