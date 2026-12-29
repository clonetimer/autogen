"""Run isolation, replay and strict local CLI."""
import json
from pathlib import Path

import numpy as np
import pytest

from phm_design.composition.documents import load_file, write_folder
from phm_design.io import digest
from phm_design.mechanism import csv_sample, compile_case, read_case
from phm_design.mechanism.__main__ import main
from phm_design.mechanism.graph import seal

EX = Path(__file__).resolve().parents[2] / "examples/mechanism"
CARD, DATA = EX / "card.json", EX / "series.csv"


def test_cli(tmp_path):
    main(["schema", "--out", str(tmp_path/"schema.json")])
    assert load_file(tmp_path/"schema.json")["properties"]["schema"]["const"] == "phm.autogen.mechanism.v1"
    folder, replay, static = (tmp_path/k for k in ("run", "replay", "static"))
    args = ["observe", "--card", str(CARD), "--csv", str(DATA), "--train-end", "128",
            "--out", str(folder)]
    main(args)
    with pytest.raises(SystemExit):
        main(args)
    main(["verify", "--run", str(folder)])
    item = read_case(folder)
    assert item["checks"]["results"] == [dict(edge="e6", unit="K", rows=60,
                                              mae=0., opposite_sign_mae=None, status="review")]
    main(["build", "--card", str(CARD), "--observations", str(folder/"observations.json"),
          "--out", str(replay)])
    assert read_case(replay)["policy"] == item["policy"]
    main(["build", "--card", str(CARD), "--out", str(static)])
    assert read_case(static)["graph"]["observed_channels"] == []
    page = tmp_path/"view.html"
    main(["view", "--run", str(folder), "--run", str(static), "--out", str(page)])
    assert item["graph"]["artifact_sha256"] in page.read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["view", "--run", str(folder), "--out", str(page)])


def test_slice_independent_of_future(tmp_path):
    card = load_file(CARD)
    sample = csv_sample(card, DATA, 128)
    files = compile_case(card, sample)
    path = tmp_path/"tail.csv"
    path.write_bytes(b"\n".join(DATA.read_bytes().splitlines()[:129]) + b"\nignored\n")
    assert compile_case(card, csv_sample(card, path, 128)) == files
    ids, units, x, s, cut, note = sample
    x2 = np.r_[x, np.full_like(x, np.inf)]
    assert compile_case(card, (ids, units, x2, np.r_[s, s], cut, note)) == files
    with pytest.raises(ValueError, match="DUPLICATE_OBSERVATIONS"):
        compile_case(card, sample, observations=files["observations.json"])


@pytest.mark.parametrize("data", [
    "", "segment,sample,run,run\n0,0,1,2", "sample,segment,run\n0,0,1",
    "segment,sample,fault\n0,0,0", "segment,sample,run\n0,0,NaN",
    "segment,sample,run\n-1,0,0", "segment,sample,run\n0,1,0",
    "segment,sample,run\n0,0", "segment,sample,run\n0,0,inf",
    "segment,sample,run\n0,0,1\n0,2,2", "segment,sample,run\n2,0,1\n1,0,1"])
def test_malformed_csv(tmp_path, data):
    path = tmp_path/"bad.csv"
    path.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError):
        csv_sample(load_file(CARD), path, max(1, data.count("\n")))


def test_clock_and_missing(tmp_path):
    card = load_file(CARD)
    card["relations"][6].pop("when")
    card["channels"][-1]["hz"] = 2
    with pytest.raises(ValueError, match="CSV_CLOCK"):
        csv_sample(card, DATA, 2)
    path = tmp_path/"x.csv"
    path.write_text("segment,sample,T_in,T_out,delta\n0,0,4,,1\n2,0,4,2,1", encoding="utf-8-sig")
    item = compile_case(card, csv_sample(card, path, 1))
    assert item["checks.json"]["results"][0]["status"] == "unavailable"
    item = compile_case(card, csv_sample(card, path, 2))
    assert item["checks.json"]["results"][0]["mae"] == 1
    assert item["checks.json"]["results"][0]["rows"] == 1


@pytest.mark.parametrize("change", ["extra", "checksum", "fake_policy", "unbound_checks", "redirect"])
def test_refuse_corruption(tmp_path, change):
    card = load_file(CARD)
    files = compile_case(card, csv_sample(card, DATA, 128))
    folder = tmp_path/"output"
    if change == "extra":
        files["extra.json"] = {}
    elif change == "checksum":
        files["knowledge.json"]["title"] = "tampered"
    elif change == "redirect":
        files["receipt.json"]["files"]["../arbitrary.json"] = "a"*64
    else:
        if change == "fake_policy":
            name = "policy.json"
            files[name]["targets"][0]["allowed"].append("T_in")
        else:
            name = "checks.json"
            files[name]["graph_sha256"] = "0"*64
        files[name] = seal({k: v for k, v in files[name].items() if k != "artifact_sha256"})
        files["receipt.json"]["files"][name] = digest(files[name])
    files["receipt.json"] = seal({k: v for k, v in files["receipt.json"].items() if k != "artifact_sha256"})
    write_folder(folder, files)
    with pytest.raises(ValueError):
        read_case(folder)


def test_invalid_input_no_output(tmp_path):
    card = tmp_path/"card.json"
    card.write_text('{"schema":1,"schema":2}')
    with pytest.raises(SystemExit):
        main(["build", "--card", str(card), "--out", str(tmp_path/"res")])
    assert not (tmp_path/"res").exists()
    assert json.loads(CARD.read_bytes())["id"] == "loop"


@pytest.mark.parametrize("op,value,n", [("eq", 1, 60), ("le", 0, 68), ("lt", 1, 68),
                                         ("gt", 1, 0), ("ge", 0, 128)])
def test_predicates_restrict_train_rows_and_block_proxies(op, value, n):
    card = load_file(CARD)
    card["relations"][6]["when"][0].update(op=op, value=value)
    files = compile_case(card, csv_sample(card, DATA, 128))
    result = files["checks.json"]["results"][0]
    assert result["rows"] == n
    assert result["status"] == ("review" if n else "unavailable")
    target = next(t for t in files["policy.json"]["targets"] if t["channel"] == "run")
    assert "delta" in target["blocked"]


@pytest.mark.parametrize("patch", [dict(unit="W"), dict(channel="missing"), dict(op="exec"),
                                   dict(channel="delta", unit="K"), dict(value=True)])
def test_condition_must_be_typed(patch):
    card = load_file(CARD)
    card["relations"][6]["when"][0].update(patch)
    with pytest.raises(ValueError):
        compile_case(card)
