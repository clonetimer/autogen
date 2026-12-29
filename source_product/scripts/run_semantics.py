"""Reproduce the label-free review and supervised field controls on synthetic inputs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

from examples.semantics.field_cases import make_cases
from examples.semantics.waveforms import make_waveforms
from phm_design.composition import schemas as v7_schemas
from phm_design.composition.documents import load_file, write_folder, write_json
from phm_design.io import digest
from phm_design.semantics import (check_annotations, evaluate_case, explore, fit_case, load_unlabeled,
                                  pretrain, read_case, read_wave_case, review, schemas)
from phm_design.semantics.reconstruct import encode, reconstruct
from phm_design.semantics.wave_view import render as render_wave
from scripts.render_semantics import render


def _csv_example(case):
    """One real export layout, with a synthetic indexed acquisition of 1,024 samples."""
    raw = case / "raw"
    with (raw / "unlabeled.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (case / "continuous.csv").open("x", encoding="utf8", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(["sample_index", "acc_x", "acc_y"])
        i = 0
        for row in rows:
            if row["session_id"] != rows[0]["session_id"]:
                continue
            with (raw / "signals" / (row["record_id"] + ".csv")).open(encoding="utf8") as f:
                for sample in csv.DictReader(f):
                    out.writerow([i, sample["acc_x"], sample["acc_y"]])
                    i += 1


def _waves(case, inputs_only):
    make_waveforms(case)
    _csv_example(case)
    data, obs = read_wave_case(case)
    catalog = load_file(case / "cards/components.json")
    files = explore(data, obs, case / "raw", components=catalog)
    write_folder(case / "review", files)
    report = files["review.json"]
    (case / "review.html").write_text(render_wave(report), encoding="utf8", newline="")
    verified = check_annotations(report, files["annotations.json"])
    assert verified["counts"]["UNKNOWN"] == len(report["queue"]) and not verified["training_ready"]
    outcome = dict(records=report["records"], devices=report["devices"], queued=len(report["queue"]),
                   sampling=report["sampling"], labels_used=False, supervised_training_ready=False)
    if inputs_only:
        return outcome
    pre = pretrain(case)
    write_folder(case / "pretrain", pre)
    rows, values, _ = load_unlabeled(data, obs, case / "raw")
    shape = encode(data, catalog, pre["encoder.json"], [values[rows[0]["record_id"]]])[0]
    assert [len(shape), len(shape[0])] == pre["reconstruction.json"]["settings"]["representation"][1:]
    trials = [pre["reconstruction.json"]]
    for seed in (37, 53):
        strategy = {**load_file(case / "cards/strategy.json"), "seed": seed}
        trials.append(reconstruct(data, catalog, strategy, rows, values)["report"])
    scores = {}
    for name in ("mean", "interpolation", "model"):
        v = [trial["macro_mae"][name] for trial in trials]
        scores[name] = dict(mean=mean(v), seed_sd=stdev(v), values=v)
    probe = dict(scope="UNLABELED_RECONSTRUCTION_ONLY", metric="masked_mae_z",
                 seeds=[trial["settings"]["strategy"]["seed"] for trial in trials],
                 device_macro=scores, runs=trials, uses_same_masks_within_run=True,
                 varies_training_and_mask_seed=True, diagnostics_validated=False, production_approved=False)
    write_json(case / "controls.json", probe)
    outcome.update(device_macro=scores, controls_sha256=digest(probe))
    return outcome


def _supervised(root):
    cases, outcomes = {}, {}
    for name in ("compressor", "inspection", "aggregated", "late", "weak", "alarm_only"):
        case = root / name
        cards, obs, needs = read_case(case)
        result = review(cards, obs, needs, case / "raw")
        cases[name] = dict(cards=cards, observations=obs, needs=needs, review=result)
        summary = dict(status=result["status"], issues=[i["code"] for i in result["issues"]])
        if name in ("compressor", "inspection"):
            files = fit_case(case)
            assert result == files["review.json"]
            write_folder(case / "fit", files)
            summary.update(compatible=result["search"]["compatible_graphs"],
                           candidates=result["search"]["shortlisted"],
                           graph=[n["component"] for n in files["graph.json"]["nodes"]],
                           fits=files["report.json"]["actual_fit_calls"])
        else:
            assert result["status"] == "BLOCKED" and result["search"] is None
            write_json(case / "review.json", result)
        outcomes[name] = summary
    (root / "field.html").write_text(render(cases), encoding="utf-8", newline="")
    # Open the independent devices only after all fitted artifacts have been written.
    for name in ("compressor", "inspection"):
        case = root / name
        ev = evaluate_case(case, case / "fit")
        write_json(case / "validation.json", ev)
        score = ev["evaluation"]
        outcomes[name].update(held_devices=score["held_devices"], metric=score["metric"],
                              worst=score["candidate"]["worst_score"], macro=score["candidate"]["macro_score"])
    return outcomes


def run(root, *, inputs_only=False):
    root = Path(root)
    make_cases(root)
    write_folder(root / "schemas", {k + ".schema.json": v for k, v in {**v7_schemas(), **schemas()}.items()})
    waves = _waves(root / "waves", inputs_only)
    result = dict(schema="phm.autogen.semantic-demo.v1", origin="synthetic", waves=waves,
                  production_approved=False)
    if not inputs_only:
        import torch
        before = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            result["cases"] = _supervised(root)
        finally:
            torch.set_num_threads(before)
    write_json(root / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    summary = run(args.out, inputs_only=args.inputs_only)
    print("Unlabeled:", summary["waves"])
    for name, item in summary.get("cases", {}).items():
        print(name, item)
