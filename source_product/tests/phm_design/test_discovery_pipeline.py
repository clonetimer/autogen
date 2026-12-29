"""Public discovery API, using only generated signals and temporary directories."""
import json
from shutil import copytree

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")

from phm_design.discovery import run


_TRAIN_FILES = ("structure-train.json", "plan.json", "components.json", "models.json")
_SCORES = ("assessment.json", "events.json")


def _config():
    return dict(
        schema="phm.autogen.discovery.v1",
        title="无标签合成信号",
        context="一条连续信号和一条阶梯信号。",
        unit="kPa",
        clock="elapsed_seconds",
        time_confirmed=True,
        clock_note="从零起每秒记录一行。",
        origin="synthetic",
        sources=[
            dict(file="slow.csv", group="slow", channels=["slow_a"]),
            dict(file="step.csv", group="step", channels=["step_a"]),
        ],
        group_labels={"slow": "慢变", "step": "阶梯"},
        channel_labels={"slow_a": "连续通道", "step_a": "阶梯通道"},
        label=None,
    )


def _signals(folder, changed=None):
    folder.mkdir()
    # Both channels share a 12-s period. Each 140-row holdout has 66 valid
    # two-point masks, above the 64-window eligibility threshold.
    t = np.arange(700)
    slow = 102 + np.sin(t / 8) + 0.2 * np.cos(t / 17) + 0.6 * np.sin(t * np.pi / 6)
    step = 100 + (t // 4) % 3
    if changed is not None:
        # Both the waveform and the discrete alphabet change, but timestamps do not.
        slow[changed] = 140 + 8 * np.cos(t[changed] / 2)
        step[changed] = 120 + t[changed] % 2
    for name, values in (("slow", slow), ("step", step)):
        np.savetxt(folder / f"{name}.csv", np.column_stack([t, values]),
                   fmt=["%d", "%.10f"], delimiter=",")
    return folder


def _load(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    root = tmp_path_factory.mktemp("discovery")
    data = _signals(root / "data")
    out = root / "out"
    run(data, _config(), out)
    return data, out


def test_outputs_and_exclusive_directory(original):
    data, out = original
    expected = (*_TRAIN_FILES, *_SCORES, "config.json", "clock.json", "selection.json",
                "structure.json", "summary.json")
    assert all(_load(out, name) for name in expected)
    plan = _load(out, "plan.json")
    assert not plan["labels_used"] and not plan["automatic_deployment"]
    assert {task["kind"] for task in plan["tasks"]} == {"forecast", "cross", "masked"}
    assert [event["channel"] for event in plan["events"]] == ["step_a"]
    rows = _load(out, "assessment.json")["results"]
    assert {r["id"] for r in rows} == {t["id"] for t in plan["tasks"]}
    one_step = next(r for r in rows if r["id"] == "step_a/forecast_1")
    assert one_step["conditional"]["changed"]["records"] == 33
    assert one_step["conditional"]["unchanged"]["records"] == 99
    event, = _load(out, "events.json")["results"]
    assert event["channel"] == "step_a"
    # Each split starts empty. The first four samples provide event context.
    assert event["records"] == 136 and event["changes"] == 34
    before = {name: (out / name).read_bytes() for name in expected}
    with pytest.raises(FileExistsError):
        run(data, _config(), out)
    assert {name: (out / name).read_bytes() for name in expected} == before


@pytest.mark.parametrize("partition", ["validation", "test"])
def test_later_values_cannot_rewrite_earlier_decisions(original, tmp_path, partition):
    _, prior = original
    changed = slice(420, 560) if partition == "validation" else slice(560, 700)
    data = _signals(tmp_path / "data", changed)
    out = tmp_path / "out"
    run(data, _config(), out)
    fixed = _TRAIN_FILES + (("selection.json",) if partition == "test" else ())
    for name in fixed:
        assert (out / name).read_bytes() == (prior / name).read_bytes(), name
    if partition == "test":
        assert _load(out, "assessment.json")["results"] != _load(prior, "assessment.json")["results"]
        event, = _load(out, "events.json")["results"]
        assert event["unseen_levels"] == event["changes"] == 136
    else:
        assert _load(out, "selection.json") != _load(prior, "selection.json")


def test_replay_reproduces_both_scores(original, tmp_path):
    data, prior = original
    out = tmp_path / "replay"
    run(data, _config(), out, replay=prior)
    for name in _SCORES:
        assert _load(out, name) == _load(prior, name)


def test_replay_rejects_modified_numeric_weights(original, tmp_path):
    data, prior = original
    altered = copytree(prior, tmp_path / "altered")
    path = altered / "models.json"

    def modify(obj):
        if "coef" in obj:
            obj["coef"][0][0] += 1.0
        return obj

    models = json.loads(path.read_text(encoding="utf-8"), object_hook=modify)
    assert models != _load(prior, "models.json")
    path.write_text(json.dumps(models, allow_nan=False), encoding="utf-8")
    with pytest.raises(ValueError):
        run(data, _config(), tmp_path / "replay", replay=altered)


@pytest.mark.parametrize("invalid", [
    {"extra": True},
    {"label": "class"},
    {"channel_labels": {"step_a": "阶梯通道"}},
])
def test_rejects_nonconforming_config(tmp_path, invalid):
    data = _signals(tmp_path / "data")
    with pytest.raises(ValueError):
        run(data, {**_config(), **invalid}, tmp_path / "out")
