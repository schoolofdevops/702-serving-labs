"""Tests run against the toy scheduler you complete (m4/toy_scheduler.py).
To test the reference instead: M4_SCHEDULER_DIR=m4/reference uv run pytest -q m4
"""
import os
import sys

d = os.environ.get("M4_SCHEDULER_DIR")
if d:
    sys.path.insert(0, os.path.abspath(d))
    import toy_scheduler  # noqa: F401  load it now, so it wins over m4/toy_scheduler.py
