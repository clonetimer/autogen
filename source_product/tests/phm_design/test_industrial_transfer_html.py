"""Offline architecture/transfer evidence can be read without installing torch."""
from copy import deepcopy

import pytest

from scripts.render_industrial_update import STRATEGIES, _waveform


SPEC = dict(id="cnn1d_c1_t32_w6_k3", family="cnn1d", samples=32,
            channels=1, width=6, kernel=3, parameters=50)


def test_search_compares_architectures_and_escapes_values():
    linear = dict(SPEC, family="linear", width=0, kernel=0, parameters=6, id="linear")
    selected = dict(SPEC, id="<script>", family="<script>")
    candidates = [dict(spec=linear, worst_endpoint=0, macro_balanced_accuracy=.5),
                  dict(spec=selected, worst_endpoint=.8, macro_balanced_accuracy=.95)]
    study = dict(selected_spec=selected, candidates=candidates)
    assert _waveform({}) == ""
    html = _waveform(dict(neural=dict(study=study)))
    assert "<script>" not in html and html.count("&lt;script&gt;") == 2
    assert all(s in html for s in ("结构搜索", "linear", "入选", "80.0%", "95.0%", "可训练参数"))


@pytest.fixture
def transfer():
    metrics = dict(tp=3, fn=1, tn=4, fp=0, faults=4, healthy=4, recall=.75,
                   false_alarm=0, balanced_accuracy=.875)
    candidates = [dict(strategy=k, artifact_sha256=str(i) * 64,
                       trainable_parameters=(0 if k == "source_only" else 26 if k == "frozen" else 50),
                       steps=0 if k == "source_only" else 10, worst_endpoint=.5,
                       macro_balanced_accuracy=.75) for i, k in enumerate(STRATEGIES)]
    study = dict(selected_spec=SPEC, selected_strategy="frozen", candidates=candidates,
                 selection_method="LEAVE_ONE_NEW_DEVICE_OUT", tie_break_order=list(STRATEGIES),
                 source_windows=48, target_windows=12, learned_encoder=True)
    controls = {c["strategy"]: dict(artifact_sha256=c["artifact_sha256"], target=dict(metrics))
                for c in candidates}
    controls["scratch"]["target"].update(tp=2, fn=2, recall=.5, balanced_accuracy=.75)
    comparisons = dict(
        source_only=dict(recall_delta=0, false_alarm_delta=0, balanced_accuracy_delta=0),
        scratch=dict(recall_delta=.25, false_alarm_delta=0, balanced_accuracy_delta=.125))
    audit = dict(selected_strategy="frozen", target_environments=["<script>"], held_sha256="b"*64,
                 controls=controls, comparisons=comparisons, reasons=[], passed=True, max_regression=0)
    model = dict(artifact_sha256=controls["frozen"]["artifact_sha256"])
    return dict(neural=dict(study=study, model=model), candidate=dict(held_sha256="b"*64),
                transfer_audit=audit, gate=dict(reasons=[]), policy=dict(max_regression=0))


def test_transfer_displays_paired_denominators_and_differences(transfer):
    before = deepcopy(transfer)
    html = _waveform(transfer)
    assert transfer == before
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert all(s in html for s in STRATEGIES.values())
    assert all(s in html for s in ("仅训练分类头 · 入选", "75.0%（3/4）", "0.0%（0/4）",
                                   "87.5%", "+25.0", "+12.5", ">26<", "迁移对照通过"))
    assert "未显示性能增益" not in html


def test_ties_are_explicit(transfer):
    audit = transfer["transfer_audit"]
    audit["controls"]["scratch"]["target"] = audit["controls"]["source_only"]["target"]
    audit["comparisons"]["scratch"] = audit["comparisons"]["source_only"]
    assert "未显示性能增益" in _waveform(transfer)


def test_single_device_and_missing_faults(transfer):
    study = transfer["neural"]["study"]
    study.update(selection_method="PRESET_SINGLE_DEVICE_NO_RANKING", learned_encoder=False,
                 selected_spec=dict(SPEC, family="linear", width=0, kernel=0, parameters=6, id="linear"))
    for item in study["candidates"]:
        item.update(worst_endpoint=None, macro_balanced_accuracy=None)
    audit = transfer["transfer_audit"]
    for control in audit["controls"].values():
        control["target"].update(tp=0, fn=0, faults=0, recall=None, balanced_accuracy=None)
    for change in audit["comparisons"].values():
        change.update(recall_delta=None, balanced_accuracy_delta=None)
    audit.update(passed=False, reasons=["target/transfer/BOTH_LABELS_REQUIRED"])
    transfer["gate"].update(reasons=audit["reasons"])
    html = _waveform(transfer)
    assert all(s in html for s in ("仅新增一台训练设备", "未排名", "固定统计量", "迁移对照未通过", "—"))
    assert "0/0" not in html


@pytest.mark.parametrize("change", [
    lambda r: r["candidate"].update(held_sha256="c"*64),
    lambda r: r["neural"]["model"].update(artifact_sha256="f"*64),
    lambda r: r["transfer_audit"]["controls"]["pooled"].update(artifact_sha256="e"*64),
    lambda r: r["transfer_audit"]["controls"]["scratch"]["target"].update(fn=4, faults=6),
    lambda r: r["transfer_audit"]["controls"]["source_only"]["target"].update(tn=7),
    lambda r: r["transfer_audit"]["comparisons"]["scratch"].update(recall_delta=float("nan")),
    lambda r: r["neural"]["study"]["candidates"][0].update(trainable_parameters="<script>"),
    lambda r: r["neural"]["study"]["candidates"].pop(),
    lambda r: r["neural"]["study"].update(selection_method="unknown"),
    lambda r: r["transfer_audit"].update(passed=False),
])
def test_conflicting_or_malformed_evidence(transfer, change):
    change(transfer)
    with pytest.raises(ValueError):
        _waveform(transfer)
