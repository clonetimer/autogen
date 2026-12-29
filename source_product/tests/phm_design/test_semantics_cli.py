"""User-facing paths, from a lone scan to a field-checked model."""
from collections import Counter
import csv
from pathlib import Path
import sys
import subprocess

import pytest

from examples.semantics.field_cases import make_cases
from examples.semantics.waveforms import make_waveforms
from phm_design.composition.documents import load_file, write_json
from phm_design.semantics import check_annotations, explore, read_wave_case
from phm_design.semantics.__main__ import main
from scripts.run_semantics import _csv_example


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    p = tmp_path_factory.mktemp("scope") / "inputs"
    make_cases(p)
    make_waveforms(p / "waves")
    _csv_example(p / "waves")
    return p


def run(*args):
    return main(list(map(str, args)))


def test_unlabeled_cli_no_invented_task_and_no_torch(root, tmp_path):
    p = tmp_path / "only"
    (p / "cards").mkdir(parents=True)
    (p / "info").mkdir()
    w = root / "waves"
    # Leave both task and components absent and make invalid sibling files.
    for name in ["cards/data.json", "info/observations.json"]:
        (p / name).write_bytes((w / name).read_bytes())
    for name in ["cards/strategy.json", "cards/task.json", "info/needs.json"]:
        (p / name).write_bytes(b"x")
    code = ("import sys;sys.path.insert(0,sys.argv.pop(1));"
            "from phm_design.semantics.__main__ import main;"
            "assert main()==0 and 'torch' not in sys.modules")
    dest = tmp_path / "packet"
    subprocess.run([sys.executable, "-I", "-S", "-c", code, str(Path(__file__).resolve().parents[2]/"src"),
                    "explore", "--case", str(p), "--raw", str(w/"raw"), "--out", str(dest)], check=True)
    result = load_file(dest/"review.json")
    assert (dest/"review.html").is_file()
    assert not result["supervised_training_ready"]
    assert load_file(dest/"profile.json")["scope"] == "UNLABELED_ONLY"
    assert load_file(dest/"information.json")["diagnostic_utility"] == "UNKNOWN"
    assert not load_file(dest/"intake.json")["deployment_timing_verified"]
    queue = result["queue"]
    assert len(queue) == 12
    assert len({q["record_id"] for q in queue}) == 12
    assert Counter(r["selection"] for r in queue) == {"coverage": 6, "contrast": 6}
    groups = Counter((r["physical_id"], r["environment_id"]) for r in queue)
    assert len(groups) == 6 and set(groups.values()) == {2}
    with (w / "raw/unlabeled.csv").open() as source:
        indexed = {r["record_id"]: r for r in csv.DictReader(source)}
    for r in queue:
        other = r["reference"]["record_id"]
        assert other != r["record_id"]
        assert all(r[k] == indexed[other][k] for k in ("physical_id", "environment_id"))
    assert not run("annotations", "--input", dest/"annotations.json", "--review", dest/"review.json",
                   "--output", tmp_path/"check.json")
    assert load_file(tmp_path/"check.json")["counts"]["UNKNOWN"] == 12
    assert run("explore", "--case", w, "--out", dest) == 2


@pytest.mark.parametrize("n", [0, -1, 65, True, 3.5])
def test_queue_limits(root, n):
    p = root / "waves"
    with pytest.raises(ValueError, match="WAVE_QUEUE_LIMIT"):
        explore(*read_wave_case(p), p/"raw", limit=n)


def test_stable_selection_and_fixed_bounds(root):
    p = root / "waves"
    a = explore(*read_wave_case(p), p/"raw", limit=4)
    b = explore(*read_wave_case(p), p/"raw", limit=4)
    assert a == b and len(a["review.json"]["queue"]) == 4
    assert "PARTIAL_COVERAGE" in {i["code"] for i in b["review.json"]["issues"]}
    whole = explore(*read_wave_case(p), p/"raw", limit=64)["review.json"]
    assert len(set(x["record_id"] for x in whole["queue"])) == whole["records"] == 48
    with pytest.raises(ValueError, match="REVIEW_MISMATCH"):
        check_annotations(whole, a["annotations.json"])


def test_continuous_single_machine_sparse_and_flat(root, tmp_path):
    p = root / "waves"
    source = tmp_path / "short.csv"
    source.write_text("sample_index,acc_x,acc_y\n" + "".join(f"{i},4,5\n" for i in range(128)))
    dest = tmp_path / "raw"
    assert run("split", "--case", p, "--input", source, "--out", dest,
               "--physical-id", "machine", "--session-id", "session", "--environment-id", "steady",
               "--start-utc", "2026-01-01T00:00:00Z") == 0
    f = explore(*read_wave_case(p), dest)
    r = f["review.json"]
    assert {"ONE_DEVICE", "FLAT_CHANNELS", "UNKNOWN_ARRIVAL"} <= {i["code"] for i in r["issues"]}
    assert r["queue"][0]["selection"] == "insufficient" and r["queue"][0]["reference"] is None
    assert not any(m["channels_with_variation"] for m in f["information.json"]["mappings"])


def test_supervised_screen_and_schema(root, tmp_path):
    assert run("schema", "--out", tmp_path/"schemas") == 0
    assert len(list((tmp_path/"schemas").glob("*.schema.json"))) == 9
    assert not run("capabilities", "--input", root/"compressor/cards/components.json",
                   "--output", tmp_path/"catalog.json")
    assert len(load_file(tmp_path/"catalog.json")["items"]) == 12
    for mode, case, code, status in [("survey", "compressor", 0, "NEEDS_SAMPLES"),
                                     ("check", "compressor", 0, "SAMPLES_CHECKED"),
                                     ("check", "late", 2, "BLOCKED"),
                                     ("survey", "weak", 2, "BLOCKED")]:
        out = tmp_path/(case+mode+".json")
        assert run(mode, "--case", root/case, "--output", out) == code
        assert load_file(out)["status"] == status
    assert run("fit", "--case", root/"weak", "--out", tmp_path/"bad") == 2
    assert not (tmp_path/"bad").exists()
    write_json(tmp_path/"bad.json", None)
    assert run("plan", "--case", root/"compressor", "--graph", tmp_path/"bad.json",
               "--output", tmp_path/"null.json") == 2


def test_numerical_workflow(root, tmp_path):
    pytest.importorskip("torch")
    assert run("pretrain", "--case", root/"waves", "--out", tmp_path/"pre") == 0
    assert load_file(tmp_path/"pre/reconstruction.json")["labels_used"] is False
    case = root/"inspection"
    assert run("plan", "--case", case, "--output", tmp_path/"planned.json") == 0
    assert run("fit", "--case", case, "--out", tmp_path/"fit") == 0
    assert load_file(tmp_path/"planned.json") == load_file(tmp_path/"fit/review.json")
    assert run("evaluate", "--case", case, "--fitted", tmp_path/"fit",
               "--output", tmp_path/"eval.json") == 0
    assert load_file(tmp_path/"eval.json")["evaluation"]["held_devices"] == 3
