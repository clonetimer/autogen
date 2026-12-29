"""Field evidence to an executable V7 plan, with separate training and validation reads."""
from __future__ import annotations

from pathlib import Path
import re

from ..composition import read_cards, evaluate
from ..composition.documents import load_file
from ..composition.study import _fit_plan, _preflight
from ..industrial.telemetry import utc
from ..io import digest
from .capability import trace
from .intake import load_batch
from .match import Matcher
from .profile import profile, measured_issues
from .protocol import assess


def read_case(path):
    path = Path(path)
    return (read_cards(path / "cards"), load_file(path / "info/observations.json"),
            load_file(path / "info/needs.json"))


def _inputs(cards, obs, needs):
    return dict(cards_sha256=digest(cards), observations_sha256=digest(obs),
                needs_sha256=digest(needs))


def _interface(cards, obs, needs):
    # Only strategy and the data snapshot date may change during supervised updates.
    return digest([{k: v for k, v in cards.items() if k != "strategy"},
                   {k: v for k, v in obs.items() if k != "as_of_utc"}, needs])


def _snapshot(directory, cards, obs, needs, *, parent=False):
    root = Path(directory)
    receipt = load_file(root / "evidence.json")
    model = load_file(root / "model.json")
    if (type(receipt) is not dict or receipt.get("schema") != "phm.autogen.field-model.v1"
            or receipt.get("evidence_sha256") != digest({k: v for k, v in receipt.items()
                                                       if k != "evidence_sha256"})
            or type(model) is not dict or model.get("artifact_sha256") != receipt.get("model_sha256")
            or receipt.get("interface_sha256") != _interface(cards, obs, needs)
            or not parent and receipt.get("inputs") != _inputs(cards, obs, needs)):
        raise ValueError("FIELD_MODEL_MISMATCH: 请核实现场测量、信息需求、模型和训练凭据是否属于同一版本。")
    refs = receipt.get("reference_hashes")
    if (type(refs) is not list or not refs
            or not all(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) for x in refs)
            or len(set(refs)) != len(refs)):
        raise ValueError("FIELD_REFERENCE_HISTORY")
    if parent and utc(receipt.get("as_of_utc")) > utc(obs["as_of_utc"]):
        raise ValueError("FIELD_SNAPSHOT_TIME: 新批次取数截点早于父模型。")
    return model, receipt


def _problem(err, path, action):
    msg = str(err)[:1200]
    code, _, detail = msg.partition(":")
    if not re.fullmatch("[A-Z][A-Z0-9_]{1,95}", code):
        code, detail = "FIELD_INTAKE", msg
    return dict(code=code, path=path, detail=detail.strip() or msg, action=action, severity="BLOCK")


def _screen(cards, obs, needs, folder=None, *, parent=None, graph=None, intake_only=False):
    issues = assess(cards, obs, needs)
    out = dict(schema="phm.autogen.semantic-review.v1", status="NEEDS_SAMPLES",
               inputs=_inputs(cards, obs, needs), issues=issues, intake=None, profile=None,
               search=None, production_approved=False)
    rows = values = proposal = previous = history = None

    def blocked():
        return any(i["severity"] == "BLOCK" for i in issues)

    if folder is not None and not blocked():
        try:
            rows, values, out["intake"] = load_batch(cards, obs, needs, folder)
            out["profile"] = profile(cards, rows, values)
            issues.extend(measured_issues(out["profile"], needs))
            if out["intake"]["arrival_scope"] == "window_latest":
                issues.append(dict(code="WINDOW_RECEIPT_ONLY", severity="WARN", path="/raw",
                                   detail="只核对整窗最晚到达时间，不能逐点确认通道时延与质量码。",
                                   action="需要逐点核对时请提供带采样时刻和到达时刻的长表。"))
            out["status"] = "SAMPLES_CHECKED"
        except (ValueError, OSError, OverflowError) as e:
            issues.append(_problem(e, "/raw", "按提示核对源表、时间戳、质量码和确认依据，重新提交。"))
    if folder is not None and not intake_only and not blocked():
        matcher = Matcher(needs, issues)
        try:
            if parent is not None:
                previous, history = _snapshot(parent, cards, obs, needs, parent=True)
                if set(history["reference_hashes"]).intersection(out["intake"]["reference_hashes"]):
                    raise ValueError("REUSED_CONFIRMATION: 新设备与历史训练记录复用了同一确认凭据。")
            proposal = _preflight(cards, rows, values, parent=previous, graph=graph, choose=matcher.choose)
            out["search"] = matcher.summary(proposal)
            for i, req in enumerate(needs["requirements"]):
                if req["priority"] == "preferred" and i not in matcher.missing and not any(
                        c["matches"][i]["met"] for c in out["search"]["candidates"]):
                    issues.append(dict(code="PREFERENCE_UNMET", path=f"/needs/requirements/{i}",
                                       severity="WARN", detail=f"候选中未覆盖偏好 {req['information']}。",
                                       action="核对组件目录、预算与搜索覆盖范围。"))
            out["plan_sha256"] = proposal["plan_sha256"]
            out["status"] = "READY"
        except (ValueError, OSError, OverflowError) as e:
            issues.append(_problem(e, "/search", "核对设备及类别覆盖、组件计算路径、迁移凭据和预算。"))
            out["rejections"] = matcher.rejections() or getattr(e, "excluded", [])
    if blocked():
        out["status"] = "BLOCKED"
    out["review_sha256"] = digest(out)
    return out, proposal, rows, values, previous, history


def review(cards, obs, needs, folder=None, *, parent=None, graph=None, intake_only=False):
    """No folder for static review. With a folder, open TRAIN only."""
    return _screen(cards, obs, needs, folder, parent=parent, graph=graph, intake_only=intake_only)[0]


def fit_case(case, *, parent=None, graph=None):
    cards, obs, needs = read_case(case)
    result, proposal, rows, values, previous, history = _screen(
        cards, obs, needs, Path(case) / "raw", parent=parent, graph=graph)
    if result["status"] != "READY":
        issue = next(i for i in result["issues"] if i["severity"] == "BLOCK")
        raise ValueError(issue["code"] + ": " + issue["detail"] + " " + issue["action"])
    model, study = _fit_plan(cards, rows, values, proposal, previous)
    study.pop("plan")
    selected = next(s for s in proposal["candidates"] if s["spec_sha256"] == model["spec_sha256"])
    proof = trace(selected)
    refs = result["intake"]["reference_hashes"] + (history["reference_hashes"] if history else [])
    evidence = dict(schema="phm.autogen.field-model.v1", inputs=result["inputs"],
                    as_of_utc=obs["as_of_utc"], interface_sha256=_interface(cards, obs, needs),
                    reference_hashes=sorted(refs), parent_evidence=history["evidence_sha256"] if history else None,
                    model_sha256=model["artifact_sha256"], study_sha256=study["study_sha256"],
                    review_sha256=result["review_sha256"], trace_sha256=digest(proof),
                    production_approved=False)
    evidence["evidence_sha256"] = digest(evidence)
    return {"review.json": result, "graph.json": model["graph"], "plan.json": proposal,
            "report.json": study, "model.json": model, "trace.json": proof, "evidence.json": evidence}


def evaluate_case(case, fitted, *, parent=None):
    """Holdout access is explicit, bound to the existing semantic and numerical snapshot."""
    cards, obs, needs = read_case(case)
    model, history = _snapshot(fitted, cards, obs, needs)
    previous = None
    if parent is not None:
        previous, prior = _snapshot(parent, cards, obs, needs, parent=True)
        if prior["evidence_sha256"] != history["parent_evidence"]:
            raise ValueError("WRONG_FIELD_PARENT")
    rows, values, audit = load_batch(cards, obs, needs, Path(case) / "raw", "VALIDATION")
    if set(history["reference_hashes"]).intersection(audit["reference_hashes"]):
        raise ValueError("REUSED_CONFIRMATION: 评估数据和训练数据复用了同一确认凭据。")
    result = evaluate(cards, model, rows, values, parent=previous)
    outcome = dict(schema="phm.autogen.field-evaluation.v1", intake=audit,
                   evidence_sha256=history["evidence_sha256"], evaluation=result, production_approved=False)
    return {**outcome, "result_sha256": digest(outcome)}
