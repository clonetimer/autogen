"""The synthetic field cases expose task evidence independently of Torch."""
from collections import Counter
from pathlib import Path
import subprocess
import sys

import pytest

from examples.semantics.field_cases import make_cases
from phm_design.composition import read_cards
from phm_design.composition.documents import load_file
from phm_design.industrial.telemetry import utc
from phm_design.semantics.intake import load_batch
from phm_design.semantics.protocol import assess


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    path = tmp_path_factory.mktemp("field") / "cases"
    make_cases(path)
    return path


def _read(path):
    return (read_cards(path / "cards"), load_file(path / "info" / "observations.json"),
            load_file(path / "info" / "needs.json"))


def test_independent_reproducible_generation_without_installed_dependencies(cases, tmp_path):
    source = Path(__file__).resolve().parents[2]
    output = tmp_path / "new"
    subprocess.run([sys.executable, "-I", "-S", "-c",
                    "import sys;sys.path[:0]=['src','.'];"
                    "from examples.semantics.field_cases import make_cases;"
                    "make_cases(sys.argv[1]);assert 'torch' not in sys.modules", str(output)],
                   cwd=source, check=True)

    def contents(path):
        return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}

    assert contents(cases) == contents(output)
    with pytest.raises(FileExistsError):
        make_cases(output)
    assert contents(cases) == contents(output)


@pytest.mark.parametrize(("name", "records", "lag"), [
    ("compressor", 8, 7200),
    ("inspection", 12, 86400),
])
def test_samples_have_later_confirmation_and_isolated_devices(cases, name, records, lag):
    cards, obs, needs = _read(cases / name)
    assert not assess(cards, obs, needs)
    assert cards["data"]["data"]["origin"] == "synthetic"
    history = set()
    for split, devices in (("TRAIN", 4), ("VALIDATION", 3)):
        rows, values, audit = load_batch(cards, obs, needs, cases / name / "raw", split)
        assert len(rows) == len(values) == records * devices
        assert audit["labels_after_decision"] == len(rows)
        assert audit["max_confirmation_lag_s"] == lag
        assert len(audit["reference_hashes"]) == len(rows)
        identifiers = {r["physical_id"] for r in rows} | set(values) | set(audit["reference_hashes"])
        assert identifiers.isdisjoint(history)
        history.update(identifiers)
        assert len({r["physical_id"] for r in rows}) == devices
        if name == "inspection":
            # Only the two measured covariates, never lab metadata or IDs.
            assert all(len(v) == 2 for v in values.values())
            assert all(type(row["label"]) is float for row in rows)
            assert audit["max_observed_delay_s"] == 30


@pytest.mark.parametrize("role", ["TRAIN", "VALIDATION"])
def test_order_is_the_discriminant_not_amplitude_or_endpoints(cases, role):
    path = cases / "compressor"
    rows, values, audit = load_batch(*_read(path), path / "raw", role)
    assert audit["receipts"] == len(rows) * 32
    marginals = {"NORMAL": Counter(), "RIPPLE": Counter()}
    for row in rows:
        signal = [v for v, in values[row["record_id"]]]
        assert len(signal) == 32 and signal[0] == signal[-1]
        assert row["label"] == ("NORMAL" if signal[4] == signal[5] else "RIPPLE")
        key = row["physical_id"], signal[0], tuple(sorted(signal))
        marginals[row["label"]][key] += 1
    assert marginals["NORMAL"] == marginals["RIPPLE"]


@pytest.mark.parametrize(("name", "blocked"), [
    ("aggregated", {"NO_CAPABILITY_INPUT", "MIN_HZ"}),
    ("alarm_only", {"MISSING_BINDING", "LABEL_VERIFICATION"}),
    ("weak", {"LABEL_VERIFICATION"}),
])
def test_acquisition_gaps_are_reported_before_samples_exist(cases, name, blocked):
    case = cases / name
    assert not list((case / "raw").glob("*.csv"))
    issues = assess(*_read(case))
    assert blocked <= {i["code"] for i in issues if i["severity"] == "BLOCK"}
    assert all(i["action"] for i in issues)


def test_late_is_a_single_arrival_one_millisecond_after_deadline(cases):
    late = cases / "late"
    control = cases / "compressor"
    assert _read(control) == _read(late)
    assert not assess(*_read(late))
    changed = []
    for file in (control / "raw").glob("*.csv"):
        left = file.read_text(encoding="utf-8").splitlines()
        right = (late / "raw" / file.name).read_text(encoding="utf-8").splitlines()
        changed.extend((file.name, a, b) for a, b in zip(left, right, strict=True) if a != b)
    (file, a, b), = changed
    assert file == "train.points.csv"
    assert [i for i, (x, y) in enumerate(zip(a.split(","), b.split(","), strict=True)) if x != y] == [4]
    event, arrival = map(utc, b.split(",")[3:5])
    assert (arrival - event).total_seconds() == 1 / 32 + 0.251
    with pytest.raises(ValueError, match="LATE_FEATURE"):
        load_batch(*_read(late), late / "raw")
