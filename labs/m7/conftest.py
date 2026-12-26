"""Lets the module 7 tests import their own files and module 2's schema check without editing shared files."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "m2"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
