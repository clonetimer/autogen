from pathlib import Path

import pytest

from phm_design.io import digest, read_json, verify
from scripts.run_mechanism_selection import common_plan, run


def test_feeder_uses_four_train_groups_and_reloads_exactly(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    original = Path.open

    def guard(path, mode="r", *args, **kwargs):
        # make_paired writes both splits. No reader may open a held-out file.
        if "r" in mode:
            assert path.name != "validation.csv"
            assert not path.name.startswith(("cycle_05_", "cycle_06_", "cycle_07_"))
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    out = tmp_path / "result"
    summary = run(out)
    assert summary == read_json(out / "summary.json")
    assert summary["reload_logits_equal"] and summary["parameters_updated"]
    assert summary["train_windows"] == 48
    assert not summary["validation_read"] and not summary["production_approved"]
    assert verify(out)["weights.pt"] == summary["weights_sha256"]
    groups = read_json(out / "groups.json")
    assert set(groups) == {f"feeder_{i:02d}" for i in range(1, 5)}
    assert all(len(g["source_files"]) == 12 and g["train_rows"] == 192 for g in groups.values())
    common = read_json(out / "plan.json")
    assert common["group_plan_sha256"] == {k: g["plan"]["plan_sha256"] for k, g in groups.items()}
    assert len(set(common["group_plan_sha256"].values())) == 4
    plans = {k: g["plan"] for k, g in groups.items()}
    with pytest.raises(ValueError, match="GROUP_SOURCE_MISMATCH"):
        common_plan(dict.fromkeys(plans, plans["feeder_01"]))
    body = {k: v for k, v in plans["feeder_02"].items() if k != "plan_sha256"}
    body["card_sha256"] = digest("different device dictionary")
    plans["feeder_02"] = {**body, "plan_sha256": digest(body)}
    with pytest.raises(ValueError, match="GROUP_SOURCE_MISMATCH"):
        common_plan(plans)
    # Each window supplies 15 within-cycle differences. Joining boundaries
    # would yield 191 differences per device instead of 180.
    assert common["candidates"][0]["sample_count"] == 12 * 15
    assert {e["kind"] for e in read_json(out / "knowledge.json")["relations"]} == {"measures"}
    topology = read_json(out / "topology.json")
    assert topology["plan_sha256"] == common["plan_sha256"]
    assert [b["component_id"] for b in topology["branches"]] == ["transient_tcn"]
    with pytest.raises(FileExistsError):
        run(out)


@pytest.mark.parametrize("change", ["order", "eligibility", "channels"])
def test_common_plan_refuses_disagreement_between_train_devices(change):
    def plan(n):
        candidate = dict(status="ELIGIBLE", component_id="transient_tcn", channels=["a", "b"],
                         relation_ids=["edge"], sample_count=192)
        body = dict(input_channels=["a", "b"], task="classification", data_role="TRAIN",
                    candidates=[candidate], resource_limits={"max_parameters": 3000000,
                                                            "max_latency_ms": 100.0})
        if n == 4:
            if change == "order":
                body["input_channels"].reverse()
            if change == "eligibility":
                candidate["status"] = "REFUSED"
            if change == "channels":
                candidate["channels"] = ["a"]
        return {**body, "plan_sha256": digest(body)}

    with pytest.raises(ValueError, match="GROUP_DISAGREEMENT"):
        common_plan({f"feeder_{n:02d}": plan(n) for n in range(1, 5)})
