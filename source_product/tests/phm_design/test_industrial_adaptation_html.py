"""Render unlabelled adaptation evidence without loading numerical providers."""
from copy import deepcopy

import pytest

from scripts.render_industrial_update import ADAPTATION_STRATEGIES, _reason, _waveform


SPEC = dict(id="cnn1d_c1_t32_w6_k3_bandpower", family="cnn1d", samples=32,
            channels=1, width=6, kernel=3, parameters=58, fusion="bandpower")
ORDER = ["source_only", "aligned", "frozen", "aligned_frozen", "finetune",
         "scratch", "scratch_long", "pooled", "ssl_frozen", "aligned_ssl"]


@pytest.fixture
def adaptation():
    hashes = {name: str(i) * 64 for i, name in enumerate(ORDER)}
    pretraining, candidates = {}, []
    for name in ORDER:
        aligned = name.startswith("aligned")
        sup = 0 if name in ("aligned", "source_only") else 20 if name == "scratch_long" else 10
        pre = 10 if name in ("ssl_frozen", "aligned_ssl") else 0
        params = 63 if pre else 0
        candidates.append(dict(strategy=name, artifact_sha256=hashes[name], steps=pre + sup,
                               trainable_parameters=26 if sup else 0, pretraining_parameters=params,
                               pretraining_steps=pre, supervised_steps=sup, alignment_fits=int(aligned),
                               worst_endpoint=.75, macro_balanced_accuracy=.875))
        if pre:
            pretraining[name] = dict(steps=pre, windows=12, trainable_parameters=params,
                                     mask_samples=8, lags=[1, 2, 4], initial_loss=.123, final_loss=.456,
                                     objective="MASKED_AUTOCORRELATION",
                                     parent_artifact_sha256=hashes["aligned" if aligned else "source_only"])
    counts = {"one": 6, "two": 6}
    alignment = dict(windows=12, device_counts=dict(counts), artifact_sha256=hashes["aligned"],
                     parent_artifact_sha256=hashes["source_only"],
                     channels=[dict(index=0, source_center=3, source_scale=5, target_center=4,
                                    target_scale=2.5, gain=2., offset=-5.)])
    data = dict(windows=12, devices=list(counts), device_counts=counts, environment_id="<script>")
    study = dict(schema="phm.autogen.adaptation.v1", selected_spec=SPEC, selected_strategy="aligned",
                 candidates=candidates, selection_method="LEAVE_ONE_NEW_DEVICE_OUT",
                 tie_break_order=ORDER[:], source_windows=48, target_windows=12, learned_encoder=True,
                 pretraining=pretraining, alignment=alignment, unlabeled=data)
    scores = dict(tp=6, fn=2, tn=5, fp=1, faults=8, healthy=6,
                  recall=.75, false_alarm=1 / 6, balanced_accuracy=19 / 24)
    controls = {k: dict(artifact_sha256=hashes[k], target=dict(scores)) for k in ORDER}
    changes = {k: dict(recall_delta=0, false_alarm_delta=0, balanced_accuracy_delta=0)
               for k in ("source_only", "scratch", "aligned")}
    audit = dict(selected_strategy="aligned", target_environments=["<script>"], held_sha256="b"*64,
                 routing="TARGET_ENVIRONMENT_ONLY",
                 controls=controls, comparisons=changes, reasons=[], passed=True, max_regression=0)
    return dict(neural=dict(study=study, model=dict(artifact_sha256=hashes["aligned"])),
                candidate=dict(held_sha256="b"*64), transfer_audit=audit,
                gate=dict(reasons=[]), policy=dict(max_regression=0))


def test_all_strategies_and_different_kinds_of_evidence(adaptation):
    before = deepcopy(adaptation)
    html = _waveform(adaptation)
    assert adaptation == before and "&lt;script&gt;" in html and "<script>" not in html
    assert set(ADAPTATION_STRATEGIES) == set(ORDER)
    assert all(label in html for label in ADAPTATION_STRATEGIES.values())
    assert all(s in html for s in ("12 个无标签窗", "时频融合", "每次留出一台新增训练设备",
                                    "仅校正通道 · 入选", "10 / 10", "63 / 26", "0 / 20",
                                    "0.123", "0.456", "1、2、4", "增益", ">-5<", "偏移",
                                    "目标工况十种策略配对比较", "75.0%（6/8）", "16.7%（1/6）",
                                    "三项对照", "未显示性能增益", "目标以外的工况沿用原诊断器"))
    assert html.index("仅校正通道 · 入选") < html.index("目标设备从零训练")
    assert "仅校正通道" in _reason("target/transfer/aligned/RECALL_REGRESSION")


def test_single_device_uses_preset_and_no_ranking(adaptation):
    study = adaptation["neural"]["study"]
    study.update(selection_method="PRESET_SINGLE_DEVICE_NO_RANKING")
    study["unlabeled"].update(devices=["one"], device_counts={"one": 12})
    study["alignment"].update(device_counts={"one": 12})
    for candidate in study["candidates"]:
        candidate.update(worst_endpoint=None, macro_balanced_accuracy=None)
    html = _waveform(adaptation)
    assert "按预设仅校正通道" in html and "未排名" in html and "冻结编码器，表中" not in html


def test_alignment_baseline_is_included_in_the_tie_check(adaptation):
    audit = adaptation["transfer_audit"]
    for row in (audit, adaptation["neural"]["study"]):
        row["selected_strategy"] = "source_only"
    adaptation["neural"]["model"]["artifact_sha256"] = audit["controls"]["source_only"]["artifact_sha256"]
    audit["controls"]["aligned"]["target"].update(tp=4, fn=4, recall=.5, balanced_accuracy=2 / 3)
    audit["comparisons"]["aligned"].update(recall_delta=.25, balanced_accuracy_delta=.125)
    html = _waveform(adaptation)
    assert "+25.0" in html and "+12.5" in html and "未显示性能增益" not in html


def test_band_power_has_its_own_label_in_the_structure_table():
    plain = {k: v for k, v in SPEC.items() if k != "fusion"}
    plain.update(id="cnn1d_c1_t32_w6_k3", parameters=50)
    candidates = [dict(spec=s, worst_endpoint=.8, macro_balanced_accuracy=.9) for s in (plain, SPEC)]
    html = _waveform(dict(neural=dict(study=dict(selected_spec=SPEC, candidates=candidates))))
    assert html.count("时频融合") == 2
    assert "cnn1d · 时频融合（相对频带能量） · 入选" in html


@pytest.mark.parametrize("change", [
    lambda r: r["neural"]["study"]["alignment"]["channels"][0].update(gain=float("inf")),
    lambda r: r["neural"]["study"]["alignment"].update(artifact_sha256="a"*64),
    lambda r: r["neural"]["study"]["unlabeled"].update(windows=20),
    lambda r: r["neural"]["study"]["pretraining"]["ssl_frozen"].update(mask_samples="<script>"),
    lambda r: r["neural"]["study"]["pretraining"]["aligned_ssl"].update(final_loss=float("nan")),
    lambda r: r["neural"]["study"]["pretraining"]["aligned_ssl"].update(parent_artifact_sha256="f"*64),
    lambda r: r["neural"]["study"]["candidates"][2].update(steps=123),
    lambda r: r["neural"]["study"].update(selection_method="PRESET_SINGLE_DEVICE_NO_RANKING"),
    lambda r: r["transfer_audit"]["comparisons"].pop("aligned"),
    lambda r: r["transfer_audit"].update(target_environments=["different"]),
    lambda r: r["transfer_audit"]["controls"].pop("ssl_frozen"),
])
def test_reject_inconsistent_adaptation_evidence(adaptation, change):
    change(adaptation)
    with pytest.raises(ValueError):
        _waveform(adaptation)
