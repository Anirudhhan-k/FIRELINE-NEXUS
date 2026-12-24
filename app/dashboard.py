"""Compatibility entry point delegating to the integrated THE FIRELINE dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

_app_dir = Path(__file__).resolve().parent
if str(_app_dir) not in sys.path:
    sys.path.insert(0, str(_app_dir))

from integrated_dashboard import main as _integrated_dashboard_main

_integrated_dashboard_main()
