"""Build and verify the offline five-dataset research suite. No downloads."""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from phm_design.composition.documents import load_file, write_json, write_folder
from phm_design.mechanism import schema, compile_case, read_case, build, policy
from phm_design.mechanism.bridge import cross_plan
from phm_design.mechanism.catalog import from_catalog
from phm_design.mechanism.view import render
from scripts.mechanism_sources import samples

KEYS = ("chiller", "hydraulic", "metro", "motor", "wind")


def run(kit, out, *, motor_zip=None, chiller_zip=None):
    kit, out = Path(kit), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    catalog = load_file(kit / "catalog.json")
    entries = {row["id"]: row for row in catalog["datasets"]}
    if (catalog["schema"] != "autogen.public-research-catalog.v1" or set(entries) != set(KEYS)
            or len(catalog["datasets"]) != len(entries)):
        raise ValueError("MECHANISM_CATALOG_SET")
    topo = load_file(kit / "evidence/chiller/topology.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        base = Path(folder)
        cases, summary = [], []
        write_json(base / "schema.json", schema())
        for key in KEYS:
            card = from_catalog(entries[key], topo if key == "chiller" else None)
            data = samples(kit, key, motor_zip=motor_zip, chiller_zip=chiller_zip)
            if data is not None:
                card["context"] += " " + data[-1]
            files = compile_case(card, data)
            write_folder(base / key, files)
            case = read_case(base / key)
            cases.append(case)
            graph = case["graph"]
            obs = files.get("observations.json", {})
            info = dict(id=key, **graph["counts"], graph_sha256=graph["artifact_sha256"],
                        measured=len(graph["observed_channels"]), train_end=obs.get("train_end"),
                        links=len(obs.get("links", [])), mask_groups=case["policy"]["mask_groups"],
                        note=files["receipt.json"]["note"])
            # Removing both catalogue masks and prior observations isolates automatic grouping.
            stripped = dict(card, relations=[e for e in card["relations"]
                                              if e["kind"] not in ("mask", "alias", "association")])
            baseline = policy(build(stripped, files.get("observations.json")))
            info["automatic_groups"] = baseline["mask_groups"]
            if key == "metro":
                path = kit / "samples/metro"
                report = cross_plan(card, path, load_file(path / "config.json"))
                if (report["graph_sha256"] != graph["artifact_sha256"]
                        or report["policy_sha256"] != case["policy"]["artifact_sha256"]):
                    raise ValueError("MECHANISM_MISMATCHED_PLAN")
                control = cross_plan(stripped, path, load_file(path / "config.json"))
                info["automatic_guard"] = [control["original_count"], control["accepted_count"]]
                write_json(base / "guard-automatic.json", control)
                write_json(base / "guard.json", report)
                info["guard"] = [report["original_count"], report["accepted_count"]]
            summary.append(info)
        write_json(base / "summary.json", summary)
        (base / "index.html").write_text(render(cases), encoding="utf-8")
        copytree(base, out)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("kit", "out", "motor-zip", "chiller-zip"):
        parser.add_argument("--"+flag, type=Path, required=flag in ("kit", "out"))
    for row in run(**vars(parser.parse_args())):
        print(row["id"], row["channels"], row["measured"], row["links"], row["edges"])
