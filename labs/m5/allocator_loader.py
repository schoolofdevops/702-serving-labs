"""Load the block allocator from a file, so the tests, the scenarios and the toy server all use one copy.

By default it is the file you edit in the lab, m5/block_allocator.py. Set M5_ALLOCATOR_FILE to load another
copy (the supplied answer lives in m5/solution/block_allocator.py).
"""
import importlib.util
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def allocator_path() -> Path:
    return Path(os.environ.get("M5_ALLOCATOR_FILE") or HERE / "block_allocator.py").resolve()


def load_allocator():
    path = allocator_path()
    spec = importlib.util.spec_from_file_location("m5_block_allocator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
