"""Pytest bootstrap: make the src/ layout importable without an editable install.

The project is pure-stdlib and the canonical test command is
``PYTHONPATH=src python3 -m unittest discover -s tests``; this conftest additionally
lets a bare ``pytest`` / ``.venv/bin/python -m pytest`` run the suite after
``scripts/solo-dev.sh`` even when the editable install could not be built offline.
"""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
