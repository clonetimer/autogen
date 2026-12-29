"""Composition documents and explicit import of V6 sample/target semantics."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..design_input import validate_contract
from ..design_input.samples import read_split
from ..design_input.sequence import normalize_numbers
from ..industrial_contracts.json_io import read_json
from ..io import digest
from .protocol import default_components, validate_cards

DOCUMENTS = ("data", "task", "components", "strategy")


def load_file(path):
    path = Path(path)
    if not path.is_file() or any(p.is_symlink() for p in (path, *path.absolute().parents)):
        raise ValueError(f"REGULAR_JSON_FILE_REQUIRED: {path.name}")
    return read_json(path)


def _parts(contract):
    issues = validate_contract(contract)
    if issues:
        raise ValueError(f"V6_CONTRACT {issues[0]['path']}: {issues[0]['hint']}")
    c = normalize_numbers(contract)
    data = dict(schema="phm.autogen.data.v1",
                **{k: c[k] for k in ("project_id", "asset", "input", "data")})
    for channel in data["input"]["channels"]:
        channel.pop("statistic", None)
        channel.pop("scale_floor", None)
    task = dict(schema="phm.autogen.task.v1", task=c["task"], objective=c["objective"])
    return data, task


def convert_v6(contract):
    """Extract an initial supervised design. No implicit migration of alert or acceptance policy."""
    data, task = _parts(contract)
    if contract["lifecycle"]["mode"] != "initial":
        raise ValueError("V6_UPDATE_NOT_A_PARENT: 请用初始合同转换，迁移时绑定 V7 父模型摘要")
    b = contract["budget"]
    strategy = dict(schema="phm.autogen.strategy.v1", mode="initial", optimizer="adam",
                    learning_rate=0.02, steps=min(500, contract.get("search", {}).get("steps", 32)),
                    max_candidates=min(32, b["max_trials"]), max_nodes=24,
                    max_parameters=b.get("max_parameters", 4096), max_macs=10_000_000,
                    max_memory_mb=b["max_memory_mb"], max_fit_seconds=b["max_fit_seconds"],
                    seed=b["seed"], max_depth=2, allow_parallel=True)
    cards = dict(data=data, task=task, components=default_components(), strategy=strategy)
    validate_cards(cards)
    return cards


def conversion_receipt(contract, cards):
    ignored = [k for k in ("monitor", "acceptance", "extensions") if k in contract]
    ignored += ["search." + k for k in contract.get("search", {}) if k != "steps"]
    ignored += ["input.channels[]." + k for k in ("statistic", "scale_floor")
                if any(k in c for c in contract["input"]["channels"])]
    return dict(schema="phm.autogen.conversion.v1", input_sha256=digest(contract),
                cards_sha256=digest(cards), excluded=ignored, resolved_strategy=cards["strategy"],
                migrated_weights=False, migrated_acceptance=False,
                note="提取观测、任务和兼容预算。使用独立组件目录和学习策略，未继承告警、验收或历史模型。")


def read_cards(folder):
    cards = {name: load_file(Path(folder) / (name + ".json")) for name in DOCUMENTS}
    validate_cards(cards)
    return cards


def write_json(path, obj):
    content = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if len(content.encode("utf-8")) > 16 * 1024 * 1024:
        raise ValueError("JSON_EXPORT_TOO_LARGE: 文件将超过 16 MiB 读取上限")
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        f.write(content)


def write_folder(folder, files):
    """Prepare JSON in isolation. Claim the destination exclusively before publication."""
    folder = Path(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        for name, obj in files.items():
            if Path(name).name != name or not name.endswith(".json"):
                raise ValueError("INVALID_EXPORT_NAME")
            write_json(Path(tmp) / name, obj)
        folder.mkdir()
        created = []
        try:
            for name in files:
                src, dst = Path(tmp) / name, folder / name
                with dst.open("xb") as target:
                    created.append(dst)
                    target.write(src.read_bytes())
        except OSError:
            for path in created:
                path.unlink(missing_ok=True)
            if not any(folder.iterdir()):
                folder.rmdir()
            raise


def write_cards(cards, folder, *, conversion=None):
    validate_cards(cards)
    files = {name + ".json": cards[name] for name in DOCUMENTS}
    if conversion is not None:
        files["conversion.json"] = conversion
    write_folder(folder, files)


def transfer_cards(cards, parent, *, trainable="head", steps=None):
    """Derive a strategy, leaving the parent and its descriptor set untouched."""
    from .learning import verify_parent

    validate_cards(cards)
    if not isinstance(parent, dict) or "artifact_sha256" not in parent:
        raise ValueError("PARENT_ARTIFACT_REQUIRED")
    result = deepcopy(cards)
    strategy = result["strategy"]
    strategy.update(mode="transfer", parent_sha256=parent["artifact_sha256"],
                    trainable=deepcopy(trainable))
    if steps is not None:
        strategy["steps"] = steps
    validate_cards(result)
    verify_parent(result, parent)
    return result


def samples(cards, folder, role="TRAIN"):
    """A co-located V6 contract, if present, must agree on inputs and label semantics."""
    from .search import capability_check

    validate_cards(cards)
    capability_check(cards)
    if role not in ("TRAIN", "VALIDATION"):
        raise ValueError("COMPOSITION_ROLE")
    root = Path(folder)
    old = root / "contract.json"
    if old.exists() or old.is_symlink():
        source = load_file(old)
        data, task = _parts(source)
        # An objective may be changed independently of the observed target.
        if digest([data, task["task"]]) != digest(normalize_numbers(
                [cards["data"], cards["task"]["task"]])):
            raise ValueError("SAMPLE_CONTRACT_MISMATCH: 数据目录的 V6 描述与当前观测或标签语义不符")
        if (role == "TRAIN" and source["lifecycle"]["mode"] == "update"
                and cards["strategy"]["mode"] != "transfer"):
            raise ValueError("INCREMENT_REQUIRES_TRANSFER")
    view = {"input": cards["data"]["input"], "task": cards["task"]["task"]}
    return read_split(root, view, role)
