"""One entry point. Source design never reads calibration or validation files."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from ..industrial import ModelRegistry, design_project
from ..industrial.telemetry import require
from ..industrial.unlabeled import check_sessions
from ..industrial_contracts import ContractRejected
from ..industrial_contracts.contracts import _fingerprint
from ..industrial_contracts.json_io import read_json
from .catalog import validate_contract
from .planner import capabilities, issue, plan_for
from .requirements import coverage, requirements
from .samples import read_split
from .sequence import SequenceClassifier, binding, cards, normalize_numbers, stage
from .tabular import design_table


@dataclass
class _Context:
    root: Path
    contract: dict
    train: list
    values: dict
    cards: dict | None = None
    config: dict | None = None
    auxiliary: list | None = None


def _stop(report, status, *issues):
    report.update(status=status, issues=list(issues))
    return None, report


def _reason(exc):
    return str(exc).encode("utf-8", "replace").decode()[:1200]


def _problem(report, exc, path):
    reason = _reason(exc)
    code = reason.split(" ", 1)[0]
    if isinstance(exc, ImportError) or code in (
            "PHM_TABLE_NEEDS_SCIKIT_LEARN", "PHM_NEURAL_REQUIRES_TORCH"):
        return _stop(report, "MISSING_BACKEND", issue(
            "/", "IMPORT", "请安装对应计算后端并检查环境依赖 " + reason))
    if isinstance(exc, sqlite3.Error):
        return _stop(report, "INVALID", issue("/registry", "REGISTRY_ERROR", reason))
    if not isinstance(exc, ContractRejected):
        return _stop(report, "INVALID", issue(path, "READ_OR_VALUE_ERROR", reason))
    if reason.startswith("INPUT_") and " [" in reason:
        path = "/" + reason.split(" [", 1)[1].split(":", 1)[0]
    if code in {"PHM_NEURAL_INSUFFICIENT_DEVICES", "PHM_TABLE_NEED_TWO_PHYSICAL_DEVICES"}:
        return _stop(report, "NEEDS_DATA", issue(path, code, "按设备留一至少需要两台不同的实体设备"))
    if "BOTH_CLASSES" in code or code == "PHM_TABLE_NEED_TWO_DEVICES_PER_DECLARED_CLASS":
        return _stop(report, "NEEDS_DATA", issue(path, code,
                     "表格每类至少覆盖两台设备，时序二分类每台训练设备需要两类样本"))
    if code == "PHM_ANOMALY_NEEDS_HEALTHY_REFERENCE":
        return _stop(report, "NEEDS_DATA", issue(path, code, "每个工况至少需两台设备共三个已确认健康窗"))
    if "FIT_SECONDS_EXCEEDED" in code:
        return _stop(report, "INFEASIBLE", issue("/budget/max_fit_seconds", code,
                     "本次拟合超时，未发布候选，请调整计算量或时限"))
    if any(key in code for key in ("BUDGET", "MEMORY_ESTIMATE", "NO_FEASIBLE_STRUCTURE")):
        return _stop(report, "INFEASIBLE", issue("/budget", code, "请核对候选规模、窗口尺寸、计算和内存预算"))
    if code in ("PHM_INTAKE_NEW_DEVICE_REQUIRED", "PHM_HISTORICAL_DEVICE_REUSED"):
        return _stop(report, "INCOMPATIBLE", issue("/train.csv", code,
                     "新增训练设备不能与父版本训练或校准设备、历次独立验证设备重叠"))
    if code == "PHM_HISTORICAL_TRAIN_WAVEFORM_REUSED":
        return _stop(report, "INCOMPATIBLE", issue("/train.csv", code,
                     "新增训练窗的非恒定数值与历史数据重复，请复核采集来源"))
    if code == "PHM_ADAPTATION_ENCODER_REQUIRED":
        return _stop(report, "INCOMPATIBLE", issue("/lifecycle/use_unlabeled", code,
                     "无标签迁移需要非线性编码器且窗口不少于 4 点，可另行评估有标签迁移"))
    if code == "PHM_REGISTRY_INPUT_CONTRACT_CHANGED":
        return _stop(report, "INCOMPATIBLE", issue("/lifecycle/parent_version", code,
                     "父版本输入语义或策略变化，请核实变更并建立独立版本序列"))
    if code in ("PHM_REGISTRY_MISSING", "PHM_ACTIVE_CHANGED", "PHM_NO_ACTIVE_MODEL"):
        return _stop(report, "NEEDS_PARENT", issue("/lifecycle/parent_version", code,
                     "请提供本地已激活版本及其对应的注册库"))
    return _stop(report, "INVALID", issue(path, code, reason))


_ERRORS = (OSError, ValueError, ImportError, RecursionError, OverflowError, sqlite3.Error)


def _changes(old, new, path=""):
    if type(old) is dict and type(new) is dict:
        for name in sorted(old.keys() | new.keys()):
            if not path and name == "lifecycle":
                continue
            key = path + "/" + name
            if name not in old or name not in new:
                yield key
            else:
                yield from _changes(old[name], new[name], key)
    elif type(old) is list and type(new) is list and len(old) == len(new):
        for i, (a, b) in enumerate(zip(old, new)):
            yield from _changes(a, b, path + "/" + str(i))
    elif _fingerprint(normalize_numbers(old)) != _fingerprint(normalize_numbers(new)):
        yield path


def _inspect(bundle, *, registry=None, contract_only=False, samples_only=False):
    root = Path(bundle)
    report = dict(schema="phm.autogen.input-check.v1", contract_valid=False, model_fitted=False,
                  independent_validation=False, production_approved=False,
                  scope="CONTRACT_ONLY", issues=[], warnings=[])
    path = "/contract.json"
    try:
        file = root / "contract.json"
        require(file.is_file() and not file.is_symlink()
                and not any(p.is_symlink() for p in file.absolute().parents), "INPUT_CONTRACT_FILE")
        c = read_json(file)
        errors = validate_contract(c)
        if errors:
            return _stop(report, "INVALID", *errors)
        identity = binding(c)
        report.update(contract_valid=True, contract_sha256=identity["contract_sha256"],
                      interface_sha256=identity["interface_sha256"], project_id=c["project_id"])
        report["requirements"] = requirements(c)
        unsupported = list(capabilities(c))
        if contract_only:
            report.update(status="VALID", capability_limits=unsupported)
            return None, report
        if any(i["code"] == "SYNC_REQUIRED" for i in unsupported):
            return _stop(report, "UNSUPPORTED", *unsupported)
        if c["data"]["origin"] == "unknown":
            return _stop(report, "NEEDS_DATA", issue("/data/origin", "SOURCE_ORIGIN_UNVERIFIED",
                         "建模前请先核实并填写数据来源"), *unsupported)
        path = "/train.csv"
        if not (root / "train.csv").exists():
            return _stop(report, "NEEDS_DATA", issue(path, "MISSING_TRAIN", "请提供训练索引及对应观测"),
                         *unsupported)
        report.update(scope="TRAIN_ONLY")
        rows, values = read_split(root, c, "TRAIN")
        report.update(train_records=len(rows), train_support=coverage(c, rows))
        ctx = _Context(root, c, rows, values)
        lifecycle = c["lifecycle"]
        updating = lifecycle["mode"] == "update"
        if lifecycle.get("use_unlabeled"):
            path = "/unlabeled.csv"
            if not (root / "unlabeled.csv").exists():
                return _stop(report, "NEEDS_DATA", issue(path, "MISSING_UNLABELED",
                                                         "请提供新设备较早的无标签会话"))
            report.update(scope="NEW_TRAIN_AND_UNLABELED")
            ctx.auxiliary, auxiliary_values = read_split(root, c, "UNLABELED")
            hashes = {_fingerprint(v) for v in auxiliary_values.values()}
            require(len(hashes) == len(ctx.auxiliary)
                    and hashes.isdisjoint(_fingerprint(v) for v in values.values()),
                    "UNLABELED_WAVEFORM_REUSED")
            check_sessions(ctx.auxiliary, rows)
            report["unlabeled_records"] = len(ctx.auxiliary)
        if samples_only:
            report.update(status="SAMPLES_VALID", capability_limits=unsupported)
            return None, report
        if unsupported:
            return _stop(report, "UNSUPPORTED", *unsupported)
        if c["input"]["layout"] == "sequence":
            path = "/train.csv"
            ctx.cards, ctx.config = cards(c, rows)
        parent = None
        if updating and registry is not None:
            path = "/lifecycle/parent_version"
            reg = ModelRegistry(registry)
            expected = lifecycle["parent_version"]
            parent = reg._input_basis(expected, rows, values)
            prior = parent.get("input_contract", {})
            if "contract" in prior and prior["interface_sha256"] != identity["interface_sha256"]:
                return _stop(report, "INCOMPATIBLE", *[
                    issue(field, "INTERFACE_CHANGED", "与已激活版本不同，请核实含义或新建独立版本序列")
                    for field in _changes(prior["contract"], c)])
            require(prior.get("interface_sha256") == identity["interface_sha256"],
                    "REGISTRY_INPUT_CONTRACT_CHANGED")
        path = "/train.csv"
        plan = plan_for(ctx, report["warnings"], parent)
        if plan["engine"] in ("numeric_table", "healthy_only"):
            from importlib.util import find_spec
            if find_spec("sklearn") is None:
                report["warnings"].append(issue("/", "SKLEARN_REQUIRED",
                    "可核对数据和候选，拟合前需要安装 scikit-learn"))
        report.update(plan=plan, plan_sha256=_fingerprint([identity["contract_sha256"], plan]))
        if updating and not parent:
            return _stop(report, "NEEDS_PARENT", issue("/lifecycle/parent_version", "ACTIVE_REQUIRED",
                         "增量预检还需 --registry 核对已激活父版本，不能单独拟合增量批次"))
        report["status"] = "READY_FOR_UPDATE_REVIEW" if updating else "READY"
        return ctx, report
    except _ERRORS as exc:
        return _problem(report, exc, path)


def check_bundle(bundle, *, registry=None, contract_only=False, samples_only=False):
    """Check a contract or preflight a design, without opening held-out files."""
    return _inspect(bundle, registry=registry, contract_only=contract_only,
                    samples_only=samples_only)[1]


def design_bundle(bundle):
    """Return (fitted predictor or None, JSON report). No implicit publication."""
    ctx, report = _inspect(bundle)
    if ctx is None:
        return None, report
    try:
        if ctx.cards is None:
            model, study = design_table(ctx.contract, ctx.train, ctx.values)
        elif "monitor" not in ctx.cards:
            from ..industrial.neural_search import search_network

            artifact, study = search_network(ctx.train, ctx.values, ctx.cards["trial"], ctx.config)
            model = SequenceClassifier(artifact, report["plan"]["output_labels"])
        else:
            with TemporaryDirectory() as tmp:
                stage(ctx.root, tmp, ctx.cards)
                model, study = design_project(tmp, neural=ctx.config)
        return model, {**report, "status": "DESIGNED", "model_fitted": True, "study": study}
    except _ERRORS as exc:
        return _problem(report, exc, "/train.csv")


def propose_bundle(bundle, registry, *, mode, activate_if_passed=False):
    """Data-steward entry. Gate on independent observations after fixing the model."""
    ctx, report = _inspect(bundle, registry=registry)
    if ctx is None:
        return report
    c = ctx.contract
    if mode not in ("initial", "update") or mode != c["lifecycle"]["mode"]:
        return _stop(report, "INVALID", issue("/lifecycle/mode", "MODE_MISMATCH",
                     "register 对应 initial，update 对应 update"))[1]
    if ctx.config is None or "monitor" not in c:
        return _stop(report, "UNSUPPORTED", issue("/task/kind", "NO_REGISTRY",
                     "当前版本登记只支持物理设备分组且启用健康监测的时序二分类"))[1]
    if "acceptance" not in c:
        return _stop(report, "INVALID", issue("/acceptance", "MISSING_GATE",
                     "登记和更新前必须明确校准与独立验收要求"))[1]
    update = mode == "update"
    missing = [name for name in (["validation"] if update else ["calibration", "validation"])
               if not (ctx.root / f"{name}.csv").is_file()]
    if missing:
        return _stop(report, "NEEDS_DATA", *[issue(f"/{name}.csv", "MISSING_ROLE",
                     "请提供与训练隔离的独立样本及对应观测") for name in missing])[1]
    report["scope"] = "OFFLINE_VERSION_REVIEW"
    path = "/calibration.csv"
    try:
        cal_file = ctx.root / "calibration.csv"
        cal = (read_split(ctx.root, c, "CALIBRATION")[0]
               if not update or cal_file.exists() or cal_file.is_symlink() else [])
        path = "/validation.csv"
        held, _ = read_split(ctx.root, c, "VALIDATION")
        reg = ModelRegistry(registry)
        receipt = {**binding(c), "plan_sha256": report["plan_sha256"]}
        with TemporaryDirectory() as tmp:
            stage(ctx.root, tmp, ctx.cards, calibration=cal, validation=held,
                  auxiliary=ctx.auxiliary, update=update)
            path = "/registry"
            report["model_fitted"] = None  # a failed transaction may already have tried fitting
            if update:
                result = reg.update(tmp, expected_active=c["lifecycle"]["parent_version"],
                                    activate_if_passed=activate_if_passed, _binding=receipt,
                                    unlabeled=tmp if ctx.auxiliary is not None else None)
            else:
                policy = dict(c["acceptance"])
                alpha = policy.pop("alpha")
                result = reg.register(tmp, policy=policy, alpha=alpha, neural=ctx.config,
                                      activate_if_passed=activate_if_passed, _binding=receipt)
        return {**report, "model_fitted": True, "independent_validation": True,
                "status": result["decision"], "version": result["version"], "review": result}
    except _ERRORS as exc:
        return _problem(report, exc, path)[1]
