"""Deterministic offline construction, replay and bounded sample import."""
from __future__ import annotations

import csv
import math
import operator
from copy import deepcopy
from pathlib import Path

import numpy as np

from ..composition.documents import load_file
from ..io import digest
from .equations import predict
from .graph import build, policy, seal, verify
from .protocol import require, validate
from .statistics import discover


def csv_sample(card, path, train_end):
    """Read only a training prefix. No timestamp inference, imputation or resampling."""
    validate(card)
    path = Path(path)
    require(path.is_file() and not any(p.is_symlink() for p in (path, *path.absolute().parents))
            and path.stat().st_size <= 32 * 1024**2, "CSV_FILE")
    require(type(train_end) is int and 1 <= train_end <= 150000, "CSV_CUT")
    known = {c["id"]: c for c in card["channels"]}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, strict=True)
        head = next(rows, [])
        ids = head[2:]
        require(head[:2] == ["segment", "sample"] and 1 <= len(ids) <= 32
                and len(set(head)) == len(head) and set(ids) <= known.keys(), "CSV_HEADER")
        require(len({known[k]["hz"] for k in ids}) == 1, "CSV_CLOCK")
        units = [known[k]["unit"] for k in ids]
        values = np.empty((train_end, len(ids)))
        segments = np.empty(train_end, dtype=np.int64)
        last, step = -1, -1
        for i in range(train_end):
            row = next(rows, [])
            require(len(row) == len(head) and all(v.isascii() and v.isdecimal() and len(v) <= 18
                                                  for v in row[:2]), "CSV_ROW", str(i+2))
            seg, index = map(int, row[:2])
            require(seg >= last and index == (step+1 if seg == last else 0), "CSV_SEQUENCE", str(i+2))
            last, step = seg, index
            segments[i] = seg
            for j, value in enumerate(row[2:]):
                if not value:
                    values[i, j] = np.nan
                else:
                    v = float(value)
                    require(math.isfinite(v), "CSV_NONFINITE", str(i+2))
                    values[i, j] = v
    return ids, units, values, segments, train_end, "已对齐 CSV，按指定训练截止行取前缀。空单元格表示缺测。"


def _checks(graph, sample):
    ids, _, x, _, cut, _ = sample
    units = {c["id"]: c["unit"] for c in graph["nodes"] if c["type"] == "channel"}
    results = []
    prefix = np.asarray(x[:cut], dtype=float)
    for edge in graph["edges"]:
        if "formula" not in edge:
            continue
        names = edge["inputs"] + edge["outputs"]
        unit = units[names[-1]]
        row = dict(edge=edge["id"], unit=unit, rows=0, mae=None, opposite_sign_mae=None,
                   status="unavailable")
        predicates = edge.get("when", [])
        if set(names + [p["channel"] for p in predicates]) <= set(ids):
            data = prefix[:, [ids.index(k) for k in names]]
            keep = np.isfinite(data).all(axis=1)
            for rule in predicates:
                signal = prefix[:, ids.index(rule["channel"])]
                compare = {"eq": operator.eq, "lt": operator.lt, "le": operator.le,
                           "gt": operator.gt, "ge": operator.ge}[rule["op"]]
                keep &= np.isfinite(signal) & compare(signal, rule["value"])
            data = data[keep]
            if len(data):
                q = predict(edge["formula"], [units[n] for n in names[:-1]], unit, data[:, :-1])
                y = data[:, -1]
                with np.errstate(over="raise", invalid="raise"):
                    try:
                        row.update(rows=len(q), mae=float(np.abs(q-y).mean()), status="review")
                        if edge["formula"]["op"] == "water_heat":
                            row["opposite_sign_mae"] = float(np.abs(-q-y).mean())
                    except FloatingPointError as exc:
                        raise ValueError("MECHANISM_RESIDUAL_OVERFLOW") from exc
        results.append(row)
    return seal(dict(schema="phm.autogen.mechanism-checks.v1", scope="TRAIN_ONLY",
                     graph_sha256=graph["artifact_sha256"], results=results,
                     note="仅完整训练行。执行 when 条件，未推断文字适用范围，残差不用于调参、自动改符号或判故障。"))


def compile_case(card, sample=None, *, observations=None):
    """Produce the JSON files for one case. Training observations may be replayed separately."""
    validate(card)
    require(sample is None or observations is None, "DUPLICATE_OBSERVATIONS")
    note = "仅依据知识卡构图。" if observations is None else "复用外部观测摘要，未重新读取波形。"
    if sample is not None:
        ids, units, x, s, cut, note = sample
        require(isinstance(note, str) and 0 < len(note) <= 1024, "SAMPLE_NOTE")
        observations = discover(ids, units, x, s, train_end=cut)
    graph = build(card, observations)
    files = {"knowledge.json": deepcopy(card), "graph.json": graph, "policy.json": policy(graph)}
    if observations is not None:
        files["observations.json"] = deepcopy(observations)
    if sample is not None:
        files["checks.json"] = _checks(graph, sample)
    files["receipt.json"] = seal(dict(schema="phm.autogen.mechanism-run.v1", id=card["id"],
                                      note=note, files={k: digest(v) for k, v in files.items()}))
    return files


def read_case(folder):
    """Verify checksums and reproduce graph and policy. A receipt is not proof of provenance."""
    folder = Path(folder)
    require(folder.is_dir() and not folder.is_symlink(), "RUN_FOLDER")
    receipt = load_file(folder / "receipt.json")
    verify(receipt, "phm.autogen.mechanism-run.v1")
    base = {"knowledge.json", "graph.json", "policy.json"}
    names = receipt.get("files")
    require(isinstance(names, dict) and set(names) in (base, base | {"observations.json"},
            base | {"observations.json", "checks.json"})
            and set(p.name for p in folder.iterdir()) == set(names) | {"receipt.json"}, "RUN_CONTENTS")
    files = {name: load_file(folder / name) for name in sorted(names)}
    require(all(digest(obj) == names[k] for k, obj in files.items()), "RUN_CHECKSUM")
    graph = build(files["knowledge.json"], files.get("observations.json"))
    rules = policy(graph)
    require(receipt.get("id") == graph["id"] and digest(graph) == names["graph.json"]
            and digest(rules) == names["policy.json"], "RUN_REPLAY")
    case = dict(graph=graph, policy=rules)
    if "checks.json" in files:
        checks = files["checks.json"]
        verify(checks, "phm.autogen.mechanism-checks.v1")
        require(checks.get("graph_sha256") == graph["artifact_sha256"] and
                checks.get("scope") == "TRAIN_ONLY", "CHECKS_BINDING")
        from .view import _checks as validate_checks
        try:
            summary = validate_checks(graph, checks)
            require(len(summary["results"]) == sum("formula" in e for e in graph["edges"])
                    and all(r["rows"] <= files["observations.json"]["train_end"]
                            for r in summary["results"]), "CHECK_COUNT")
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError("MECHANISM_CHECKS_INVALID") from exc
        case["checks"] = checks
    return case
