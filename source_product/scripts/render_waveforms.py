"""Standalone entry point for the packaged offline waveform viewer."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phm_design.semantics.wave_view import main, render

__all__ = ["main", "render"]


if __name__ == "__main__":
    main()
