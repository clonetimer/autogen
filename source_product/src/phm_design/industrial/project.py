"""Filesystem entry point. Protected manifests are opened only by the caller."""
from pathlib import Path

from ..industrial_contracts.json_io import read_json
from .workflow import Monitor


def fit_project(project, **options):
    """Open only the four design cards and the TRAIN CSVs they declare."""
    root = Path(project)
    return Monitor(read_json(root / "equipment.json"), read_json(root / "train.json"),
                   read_json(root / "trial.json"), read_json(root / "monitor.json"),
                   root / "train", **options)
