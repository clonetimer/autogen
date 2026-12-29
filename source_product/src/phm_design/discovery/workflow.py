"""One unlabeled run with strictly separated preparation, selection and evaluation."""
from __future__ import annotations

from pathlib import Path

from ..composition import default_components
from ..composition.documents import load_file, write_folder
from ..io import digest
from . import events, regression
from .clock import load_series
from .design import MIN_WINDOWS, compile_plan, schema, validate
from .structure import describe


def _seal(doc):
    return dict(**doc, artifact_sha256=digest(doc))


def _check(doc, schema_name):
    if (not isinstance(doc, dict) or doc.get("schema") != schema_name
            or doc.get("artifact_sha256") != digest({k: v for k, v in doc.items() if k != "artifact_sha256"})):
        raise ValueError("DISCOVERY_ARTIFACT_CHANGED")


def _read(folder, config):
    validate(config)
    t, x, s, audit = load_series(folder, config["sources"], clock=config["clock"])
    if len(t) < 5*MIN_WINDOWS:
        raise ValueError("DISCOVERY_TOO_SHORT: 每次采集至少需要 320 行。")
    return (t, x, s), audit


def _split(data, start, end):
    return tuple(a[start:end] for a in data)


def _prepare(train, config, ids):
    info = describe(*train, config["sources"])
    changes = events.fit_events(*train[1:], ids)
    plan = compile_plan(info, train[2], changes)
    return info, changes, plan


def _train(train, config, plan, components, changes):
    fits = regression.fit(train, plan, config, components)
    return _seal(dict(schema="phm.autogen.discovery-models.v1", scope="TRAIN_ONLY",
                      config_sha256=digest(config), plan_sha256=digest(plan),
                      components_sha256=digest(components), strategy_sha256=digest(regression.strategy()),
                      regressors=fits, events=changes))


def _choose(validation, plan, models):
    choices = regression.compare(validation, plan, models["regressors"])
    change_choices = events.select_events(models["events"], *validation[1:])
    return _seal(dict(schema="phm.autogen.discovery-selection.v1", **choices,
                      models_sha256=models["artifact_sha256"], events=change_choices))


def _verify(files):
    summary = files["summary.json"]
    _check(summary, "phm.autogen.discovery-summary.v1")
    actual = {name: digest(v) for name, v in files.items() if name != "summary.json"}
    if summary["hashes"] != actual:
        raise ValueError("DISCOVERY_REPORT_CHANGED")


def _read_run(folder):
    keys = ("input.schema", "config", "clock", "structure-train", "plan", "components", "strategy",
            "models", "selection", "assessment", "events", "structure", "summary")
    files = {k+".json": load_file(Path(folder) / (k+".json")) for k in keys}
    _verify(files)
    return files


def _restore(replay, inputs):
    files = _read_run(replay)
    summary = files["summary.json"]
    if any(digest(doc) != summary["hashes"].get(k) for k, doc in inputs.items()):
        raise ValueError("DISCOVERY_REPLAY_INPUT_MISMATCH")
    models, selection = files["models.json"], files["selection.json"]
    _check(models, "phm.autogen.discovery-models.v1")
    _check(selection, "phm.autogen.discovery-selection.v1")
    if (summary["hashes"]["models.json"] != digest(models)
            or summary["hashes"]["selection.json"] != digest(selection)
            or selection["models_sha256"] != models["artifact_sha256"]
            or models["plan_sha256"] != digest(inputs["plan.json"])):
        raise ValueError("DISCOVERY_LOCK_MISMATCH")
    return models, selection, summary


def run(data, config, out, *, replay=None, plan_only=False):
    """Write a new evidence folder. Replay requires identical inputs and a trusted original run."""
    if Path(out).exists():
        raise FileExistsError(out)
    if plan_only and replay is not None:
        raise ValueError("DISCOVERY_MODE")
    series, audit = _read(data, config)
    a, b = audit["train_end"], audit["records"]*4//5
    train = _split(series, 0, a)
    info, changes, plan = _prepare(train, config, audit["channels"])
    components = default_components()
    files = {"input.schema.json": schema(), "config.json": config, "clock.json": audit,
             "strategy.json": regression.strategy(), "structure-train.json": info,
             "plan.json": plan, "components.json": components}
    if plan_only:
        write_folder(out, files)
        return files
    if replay is None:
        models = _train(train, config, plan, components, changes)
        selection = _choose(_split(series, a, b), plan, models)
    else:
        models, selection, previous = _restore(replay, files)
    # Nothing downstream changes the task definitions, fitted state or validation choices.
    test = _split(series, b, None)
    assessment = regression.compare(test, plan, models["regressors"], decisions=selection["decisions"])
    assessment["selection_sha256"] = selection["artifact_sha256"]
    transition = events.score_events(models["events"], selection["events"], *test[1:])
    full = describe(*series, config["sources"], scope="FULL_DESCRIPTIVE")
    files.update({"models.json": models, "selection.json": selection, "assessment.json": assessment,
                  "events.json": transition, "structure.json": full})
    files["summary.json"] = _seal(dict(
        schema="phm.autogen.discovery-summary.v1", origin=config["origin"], unit=config["unit"],
        train_end=a, validation_end=b, records=len(series[0]), split="chronological_60_20_20",
        segments=audit["segments"], test_regressions=len(assessment["results"]),
        test_transitions=len(transition["results"]), labels_used=False, production_approved=False,
        scope="EXPLORATORY_SAME_ACQUISITION", hashes={k: digest(v) for k, v in files.items()},
    ))
    if replay is not None and files["summary.json"] != previous:
        raise ValueError("DISCOVERY_REPLAY_NUMERIC_MISMATCH: 请检查依赖版本、处理器或数值环境。")
    write_folder(out, files)
    return files


def view_payload(data, folder):
    """Check original CSVs and output integrity before embedding actual measurements."""
    f = _read_run(folder)
    config = f["config.json"]
    (t, x, s), audit = _read(data, config)
    if audit != f["clock.json"]:
        raise ValueError("DISCOVERY_CSV_CHANGED")
    return {**config, "schema": "phm.autogen.discovery-view.v1", "audit": audit,
            "train_end": audit["train_end"], "validation_end": f["summary.json"]["validation_end"],
            "elapsed": t.tolist(), "values": x.tolist(), "segments": s.tolist(),
            "structure": f["structure.json"], "results": f["assessment.json"]["results"],
            "events": f["events.json"]["results"]}
